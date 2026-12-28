//! A check of the recorded command lists for missing barriers.
//!
//! Commands of one queue that are not separated by a barrier may run at the
//! same time on many devices (and do on RADV), even when they sit in
//! different submissions: submission order alone makes no write visible.
//! Other drivers run consecutive dispatches one after the other, where a
//! missing barrier never shows. This check does not depend on the driver:
//! while a sequence is recorded it follows, per buffer, what the commands
//! since the last barrier wrote, and reports a command that reads it.
//!
//! What a dispatch reads and writes comes from its SPIR-V: a binding is
//! read when the shader loads through it (or uses it in an atomic), and
//! written when it stores through it. The ranges inside a buffer are not
//! known for dispatches (they follow from push constants and indices), so a
//! dispatch counts as touching the whole buffer of a binding; fills, copies
//! and the arguments of an indirect dispatch have their exact ranges. A
//! read after a write in the same buffer without a barrier in between is
//! therefore reported even when the two ranges happen not to overlap; such
//! a pair needs a barrier anyway or a reason it does not.
//!
//! A write into what an earlier command read or wrote is as wrong as that. There one work buffer
//! with many regions is the rule, so these pairs are compared by their ranges
//! ([`crate::hazard_ranges`]): two that meet are refused, and a pair with a kernel of unknown
//! ranges is listed ([`Checker::unknown`]). `moe kernels` fails if any such pair is left.
//!
//! Two dispatches of the same kernel are parts of one stage, and not
//! reported against each other, in two cases only ([`same_stage`]): pieces of
//! a stage the planner cut along its units (everything equal but the control
//! slot and the unit offset), and parts of one matrix over the segments of
//! its arena placement, for the kernels named in [`MATRIX_SEGMENT_KERNELS`]
//! (they differ only in the words and the binding that select the segment).
//! Any other pair of the same kernel without a barrier, for example a chain
//! where one layer reads what the same kernel wrote for the layer before,
//! is reported.
//!
//! Every recorded sequence counts from its start: a sequence is replayed
//! only after the previous one has finished (its fences were waited for),
//! and [`crate::device::Gpu::record`] puts a barrier in front of every
//! submission, which makes those writes visible to it.
//! Inside a sequence, submissions count as one stream (a batched replay
//! submits them back to back), unless the caller waits after each one
//! ([`Checker::submission_waited`]).

use std::collections::{BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Mutex;

use crate::device::{BINDINGS, BufferId, Cmd, GridSrc, PC_WORDS, PipelineId};
use crate::hazard_ranges::{self, Span};

/// How a shader uses one binding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Access {
    /// The shader loads through the binding.
    pub read: bool,
    /// The shader stores through the binding.
    pub write: bool,
}

/// Environment variable that switches the check on (`1`) or off (`0`), or
/// makes it print every finding to stderr instead of refusing the sequence
/// (`report`). Without it the check refuses in builds with debug assertions
/// (tests) only.
pub const CHECK_ENV: &str = "MOE_VK_CHECK_BARRIERS";

/// Whether findings are only printed ([`CHECK_ENV`] is `report`).
pub fn report_only() -> bool {
    std::env::var(CHECK_ENV).is_ok_and(|v| v.trim() == "report")
}

/// Whether recorded sequences are checked: by [`CHECK_ENV`], else in builds
/// with debug assertions.
pub fn enabled() -> bool {
    match std::env::var(CHECK_ENV) {
        Ok(v) => v.trim() != "0",
        Err(_) => cfg!(debug_assertions),
    }
}

/// The pairs of kernels of all sequences so far whose writes nobody could judge.
static UNKNOWN: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Notes pairs for [`unknown_pairs`].
pub(crate) fn note_unknown(pairs: BTreeSet<String>) {
    if !pairs.is_empty() {
        let mut all = UNKNOWN.lock().unwrap_or_else(|e| e.into_inner());
        all.extend(pairs);
    }
}

/// Pairs of kernels without a barrier between them, one of which writes a buffer the other uses,
/// and whose ranges are not known: over all sequences this process has checked.
pub fn unknown_pairs() -> Vec<String> {
    let all = UNKNOWN.lock().unwrap_or_else(|e| e.into_inner());
    all.iter().cloned().collect()
}

const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_PTR_ACCESS_CHAIN: u32 = 67;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
const OP_DECORATE: u32 = 71;
const OP_COPY_OBJECT: u32 = 83;
const OP_FUNCTION_CALL: u32 = 57;
const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_STORE: u32 = 228;
const OP_ATOMIC_FIRST_RMW: u32 = 229; // OpAtomicExchange
const OP_ATOMIC_LAST_RMW: u32 = 242; // OpAtomicXor
const OP_ATOMIC_FADD: u32 = 6035;
const OP_ATOMIC_FMIN: u32 = 5614;
const OP_ATOMIC_FMAX: u32 = 5615;
const OP_COOPERATIVE_MATRIX_LOAD: u32 = 4457;
const OP_COOPERATIVE_MATRIX_STORE: u32 = 4458;
const DECORATION_BINDING: u32 = 33;
const DECORATION_SET: u32 = 34;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_BUFFER: u32 = 12;

/// The use of every binding of descriptor set 0 by a compute shader.
///
/// A module that cannot be read counts as reading and writing every binding
/// (the check then reports more, never less).
pub fn spirv_access(spirv: &[u32]) -> [Access; BINDINGS] {
    let all = [Access {
        read: true,
        write: true,
    }; BINDINGS];
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return all;
    }
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut set: HashMap<u32, u32> = HashMap::new();
    // Pointer id -> the buffer variable it points into.
    let mut root: HashMap<u32, u32> = HashMap::new();
    let mut acc: HashMap<u32, Access> = HashMap::new();
    let mut i = 5;
    while i < spirv.len() {
        let word = spirv[i];
        let count = (word >> 16) as usize;
        let op = word & 0xFFFF;
        if count == 0 || i + count > spirv.len() {
            return all;
        }
        let a = &spirv[i + 1..i + count];
        let mut touch = |ptr: u32, read: bool, write: bool| {
            if let Some(v) = root.get(&ptr) {
                let e = acc.entry(*v).or_default();
                e.read |= read;
                e.write |= write;
            }
        };
        match op {
            OP_DECORATE if a.len() >= 3 && a[1] == DECORATION_BINDING => {
                binding.insert(a[0], a[2]);
            }
            OP_DECORATE if a.len() >= 3 && a[1] == DECORATION_SET => {
                set.insert(a[0], a[2]);
            }
            OP_VARIABLE if a.len() >= 3 && matches!(a[2], STORAGE_BUFFER | STORAGE_UNIFORM) => {
                root.insert(a[1], a[1]);
            }
            OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            | OP_COPY_OBJECT
                if a.len() >= 3 =>
            {
                if let Some(v) = root.get(&a[2]).copied() {
                    root.insert(a[1], v);
                }
            }
            OP_LOAD if a.len() >= 3 => touch(a[2], true, false),
            OP_ATOMIC_LOAD if a.len() >= 3 => touch(a[2], true, false),
            OP_COOPERATIVE_MATRIX_LOAD if a.len() >= 3 => touch(a[2], true, false),
            OP_COOPERATIVE_MATRIX_STORE if a.len() >= 2 => touch(a[0], false, true),
            OP_STORE if !a.is_empty() => touch(a[0], false, true),
            OP_ATOMIC_STORE if !a.is_empty() => touch(a[0], false, true),
            OP_COPY_MEMORY if a.len() >= 2 => {
                touch(a[0], false, true);
                touch(a[1], true, false);
            }
            OP_ATOMIC_FIRST_RMW..=OP_ATOMIC_LAST_RMW
            | OP_ATOMIC_FADD
            | OP_ATOMIC_FMIN
            | OP_ATOMIC_FMAX
                if a.len() >= 3 =>
            {
                touch(a[2], true, true)
            }
            // A pointer handed to a function: anything may happen to it.
            OP_FUNCTION_CALL if a.len() >= 3 => {
                for p in &a[3..] {
                    touch(*p, true, true);
                }
            }
            _ => {}
        }
        i += count;
    }
    let mut out = [Access::default(); BINDINGS];
    for (var, b) in binding {
        if set.get(&var).copied().unwrap_or(0) != 0 || !root.contains_key(&var) {
            continue;
        }
        if let (Some(slot), Some(a)) = (out.get_mut(b as usize), acc.get(&var)) {
            slot.read |= a.read;
            slot.write |= a.write;
        }
    }
    out
}

/// Adds to a module words from which [`spirv_access`] reads `access`. For the stand-ins of a
/// walk, which no device runs: the check then sees what the kernels themselves do.
pub(crate) fn declare(spirv: &mut Vec<u32>, access: &[Access; BINDINGS]) {
    // Ids no module here has; the words are not valid SPIR-V.
    const FIRST: u32 = 1 << 20;
    for (id, (binding, a)) in (FIRST..).step_by(2).zip(access.iter().enumerate()) {
        let mut word = |op: u32, args: &[u32]| {
            spirv.push(((args.len() as u32 + 1) << 16) | op);
            spirv.extend_from_slice(args);
        };
        word(OP_DECORATE, &[id, DECORATION_BINDING, binding as u32]);
        word(OP_VARIABLE, &[0, id, STORAGE_BUFFER]);
        if a.read {
            word(OP_LOAD, &[0, id + 1, id]);
        }
        if a.write {
            word(OP_STORE, &[id, 0]);
        }
    }
}

/// A range of a buffer touched since the last barrier, with the command
/// that touched it.
#[derive(Debug, Clone)]
struct Touch {
    buffer: BufferId,
    lo: u64,
    hi: u64,
    by: By,
    cmd: Option<DispatchKey>,
    range: Range,
}

/// The words of a touch.
#[derive(Debug, Clone)]
enum Range {
    /// From the push constants, or the bytes of a fill or copy.
    Words(Rc<[Span]>),
    /// A listed kernel that uses the whole buffer.
    Whole,
    /// A kernel [`crate::hazard_ranges`] does not list.
    Unknown,
}

impl Range {
    fn of(spans: Option<Vec<Span>>) -> Range {
        spans.map_or(Range::Whole, |s| Range::Words(s.into()))
    }

    /// Whether two touches of one buffer meet; `None` if that is not known.
    fn meets(&self, o: &Range) -> Option<bool> {
        match (self, o) {
            (Range::Words(a), Range::Words(b)) => {
                Some(a.iter().any(|x| b.iter().any(|y| x.meets(y))))
            }
            (Range::Unknown, _) | (_, Range::Unknown) => None,
            _ => Some(true),
        }
    }

    fn text(&self) -> String {
        match self {
            Range::Words(s) => format!("{s:?}"),
            Range::Whole => "all of it".into(),
            Range::Unknown => "unknown words".into(),
        }
    }
}

/// A command for reports. Its text is made when something is found.
#[derive(Debug, Clone)]
struct By {
    submission: usize,
    command: usize,
    what: What,
}

#[derive(Debug, Clone)]
enum What {
    Dispatch(PipelineId),
    Other(std::rc::Rc<str>),
}

impl What {
    fn text(&self, name: &dyn Fn(PipelineId) -> String) -> String {
        match self {
            What::Dispatch(p) => format!("dispatch `{}`", name(*p)),
            What::Other(text) => text.to_string(),
        }
    }
}

impl By {
    fn text(&self, name: &dyn Fn(PipelineId) -> String) -> String {
        let what = self.what.text(name);
        format!(
            "{what} (submission {}, command {})",
            self.submission, self.command
        )
    }
}

/// Kernel, buffers and push constants of a dispatch.
type DispatchKey = (PipelineId, [BufferId; BINDINGS], [u32; PC_WORDS]);

/// Push-constant word with the first unit of a piece (prefill kernels).
const UNIT_OFFSET_WORD: usize = PC_WORDS - 1;

/// Kernels that run one matrix in parts over the segments of its arena
/// placement, with a barrier only before the first part. The parts differ
/// only in the push-constant words of [`SEGMENT_WORDS`] (rows of the segment,
/// word offset of its weights, first row) and in the buffer at
/// [`SEGMENT_BINDING`] (the arena chunk); input and output bases are the same,
/// and every part writes only its own output rows. Each entry names the
/// places that cut a matrix this way.
pub const MATRIX_SEGMENT_KERNELS: &[(&str, &str)] = &[
    ("trunk-prod/", "trunk.rs: the products of the trunk"),
    (
        "dense/",
        "dense.rs: `DenseOp` and `dense_stages` (attention, MTP)",
    ),
    (
        "head-logits/",
        "head.rs: logits of all rows and the list of the head",
    ),
    (
        "pf-prod/",
        "prefill_ops.rs: `prod_pieces` of the prefill path",
    ),
];
/// See [`MATRIX_SEGMENT_KERNELS`].
pub const SEGMENT_WORDS: [usize; 3] = [1, 2, 8];
/// See [`MATRIX_SEGMENT_KERNELS`].
pub const SEGMENT_BINDING: usize = 1;

/// How two dispatches of one kernel without a barrier between them are
/// independent, if they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SameStage {
    /// Pieces of one stage cut along its units: everything equal but the
    /// control slot (word 0) and the unit offset of the prefill kernels.
    Pieces,
    /// Parts of one matrix over the segments of its placement (a declared
    /// kernel of [`MATRIX_SEGMENT_KERNELS`]).
    Segments,
    /// Two stages whose ranges, from their push constants, do not meet
    /// ([`disjoint_products`], [`crate::prefill::gdplag::apart`]), or parts of the index scores ([`score_parts`]).
    Disjoint,
}

/// Two products that only store (gate and latent input of one block) from
/// the same input: neither writes what the other reads or writes. Input and
/// output rows, bases and strides are push constants of the kernel.
fn disjoint_products(a: &DispatchKey, b: &DispatchKey, names: [&str; 2]) -> bool {
    const ROWS: u32 = crate::trunk::MAX_STAGE;
    // The columns of the matrix are in the name.
    let cols = |n: &str| -> Option<u32> {
        let stores = n.starts_with("trunk-prod/") && n.contains("/store");
        let mut parts = n.split('/').filter(|_| stores);
        parts.find_map(|p| p.strip_prefix('c').and_then(|c| c.parse().ok()))
    };
    let [Some(columns), Some(other)] = names.map(cols) else {
        return false;
    };
    if columns != other {
        return false;
    }
    let (p, q) = (&a.2, &b.2);
    // Same input, same stride of the output rows.
    if p[4] != q[4] || p[5] != q[5] || p[7] != q[7] || p[7] == 0 {
        return false;
    }
    let apart = |x: u32, n: u32, y: u32, m: u32| x + n <= y || y + m <= x;
    // Inside one row of the output the two ranges lie side by side.
    let row = p[6].min(q[6]);
    let side =
        apart(p[6], p[1], q[6], q[1]) && p[6] - row + p[1] <= p[7] && q[6] - row + q[1] <= p[7];
    let input = (p[4], (ROWS - 1) * p[5] + columns);
    side && [p, q]
        .iter()
        .all(|w| apart(input.0, input.1, w[6], (ROWS - 1) * w[7] + w[1]))
}

/// The state pool in the projections of a recurrent mixer.
const POOL_BINDING: usize = 5;

/// Two products that store (or activate and store) their rows, with the ranges they read and
/// write from their push constants: no range one writes meets a range of the other. For any
/// inputs and strides; every range counts up to the largest number of rows of a pass.
///
/// One of the two may be the projections of a recurrent mixer (`/conv-`, or the tile in its place,
/// `mixer-input/`, with the same bindings and push constants): they store their rows the same way.
/// Besides, they move the window of the convolution in the state pool ([`POOL_BINDING`]), so the
/// other one must not have that buffer as its input or output.
fn products_apart(a: &DispatchKey, b: &DispatchKey, names: [&str; 2]) -> bool {
    const ROWS: u64 = crate::trunk::MAX_STAGE as u64;
    // The one width the tile reads; its name does not say it.
    const TILE_COLUMNS: u64 = 3072;
    // Input and output of a product, in words of its buffers.
    let tile = |name: &str| name.starts_with("mixer-input/") && !name.contains("-joined");
    let conv =
        |name: &str| tile(name) || (name.starts_with("trunk-prod/") && name.contains("/conv-"));
    let on_pool = |c: &DispatchKey, o: &DispatchKey| o.1[2..=3].contains(&c.1[POOL_BINDING]);
    match names.map(conv) {
        [true, true] => return false,
        [true, false] if on_pool(a, b) => return false,
        [false, true] if on_pool(b, a) => return false,
        _ => {}
    }
    let ranges = |k: &DispatchKey, name: &str| -> Option<[(u64, u64); 2]> {
        let stores = name.starts_with("dense/")
            || conv(name)
            || (name.starts_with("trunk-prod/")
                && (name.contains("/store") || name.contains("/act-")));
        let cols: u64 = if tile(name) {
            TILE_COLUMNS
        } else {
            name.split('/')
                .find_map(|p| p.strip_prefix('c').and_then(|n| n.parse().ok()))?
        };
        let p = |i: usize| u64::from(k.2[i]);
        // The rows of a segment start at word 8.
        stores.then(|| {
            [
                (p(4), p(4) + (ROWS - 1) * p(5) + cols),
                (p(6), p(6) + (ROWS - 1) * p(7) + p(8) + p(1)),
            ]
        })
    };
    let (Some([ia, oa]), Some([ib, ob])) = (ranges(a, names[0]), ranges(b, names[1])) else {
        return false;
    };
    let apart = |x: (u64, u64), y: (u64, u64)| x.1 <= y.0 || y.1 <= x.0;
    apart(oa, ob) && apart(oa, ib) && apart(ob, ia)
}

/// The routed experts of a block and the projections of the mixer in front of it
/// ([`crate::decode_order::DecodeOrder::early`]). Both use the work buffer: the experts read the
/// latent input of every row, the projections read their own input and write their rows. These
/// ranges, from the push constants and up to the largest number of rows of a pass, must not meet.
/// Whatever else one of the two writes, the other must not have at all.
fn experts_apart(a: &DispatchKey, b: &DispatchKey, names: [&str; 2]) -> bool {
    const ROWS: u64 = crate::trunk::MAX_STAGE as u64;
    const LATENT: u64 = 768;
    // The combined kernel, the only one whose source has these bindings.
    let experts = |n: &str| n.starts_with("expert-pair/");
    let projections = |n: &str| {
        (n.starts_with("mixer-input/") && !n.contains("-joined"))
            || (n.starts_with("trunk-prod/") && n.contains("/conv-"))
    };
    let (e, p) = if experts(names[0]) && projections(names[1]) {
        (a, b)
    } else if experts(names[1]) && projections(names[0]) {
        (b, a)
    } else {
        return false;
    };
    // Experts: 1 weights, 2 latent input, 3 outputs, 4 masks, 5 tables; they write 3 and 4.
    // Projections: 1 weights, 2 and 3 work buffer, 4 parameters, 5 state pool; they write 3 and 5.
    let own = |o: &DispatchKey, buffer: BufferId| !o.1[1..].contains(&buffer);
    if !(own(p, e.1[3]) && own(p, e.1[4]) && own(e, p.1[POOL_BINDING])) {
        return false;
    }
    let work = p.1[3];
    if [1, 3, 4, 5].iter().any(|i| e.1[*i] == work) {
        return false;
    }
    let word = |k: &DispatchKey, i: usize| u64::from(k.2[i]);
    let read = (word(e, 4), word(e, 4) + (ROWS - 1) * word(e, 5) + LATENT);
    let written = (
        word(p, 6),
        word(p, 6) + (ROWS - 1) * word(p, 7) + word(p, 8) + word(p, 1),
    );
    e.1[2] != work || read.1 <= written.0 || written.1 <= read.0
}

/// The two kernels for expert tiles of the prompt path ([`crate::prefill`]): the pair leaves out
/// the tiles with few rows, the other one does only those. A tile belongs to one of them, and both
/// write the rows of their tiles. Everything that says where these are must be the same.
fn tiles_shared_out(a: &DispatchKey, b: &DispatchKey, names: [&str; 2]) -> bool {
    let small = |n: &str| n.starts_with("pf16/small8/");
    let pair = |n: &str| n.starts_with("pf16/pair/") && n.split('/').any(|p| p == "over8");
    let half = |n: &str| ["/up/", "/down/"].map(|h| n.contains(h));
    ((small(names[0]) && pair(names[1])) || (pair(names[0]) && small(names[1])))
        && half(names[0]) == half(names[1])
        && a.1 == b.1
        && (1..UNIT_OFFSET_WORD).all(|i| a.2[i] == b.2[i])
}

/// The activation of the shared expert and the norm of the routed sum in the draft block
/// ([`crate::mtp`]): modes 3 and 4 of one kernel, each in regions of its own.
fn draft_vectors_apart(a: &DispatchKey, b: &DispatchKey, name: &str) -> bool {
    name.starts_with("mtp-vec/") && a.0 == b.0 && a.1 == b.1 && {
        let modes = (a.2[1].min(b.2[1]), a.2[1].max(b.2[1]));
        modes == (3, 4)
    }
}

/// Scores of the key buffers and of the pending slots: own positions, and
/// counters that every part only adds to atomically.
fn score_parts(a: &DispatchKey, b: &DispatchKey, name: &str) -> bool {
    name.starts_with("idx-score")
        && (0..BINDINGS).all(|i| i == SEGMENT_BINDING || a.1[i] == b.1[i])
        && (3..PC_WORDS).all(|i| a.2[i] == b.2[i])
}

/// [`SameStage::Pieces`].
fn pieces(a: &DispatchKey, b: &DispatchKey) -> bool {
    let words = |k: &DispatchKey| {
        let mut w = k.2;
        (w[0], w[UNIT_OFFSET_WORD]) = (0, 0);
        w
    };
    a.0 == b.0 && a.1 == b.1 && words(a) == words(b)
}

/// Whether `a` and `b` (same kernel `name`) are parts of one stage.
pub fn same_stage(a: &DispatchKey, b: &DispatchKey, name: &str) -> Option<SameStage> {
    if a.0 != b.0 {
        return None;
    }
    if pieces(a, b) {
        return Some(SameStage::Pieces);
    }
    let pcs: Vec<usize> = (1..PC_WORDS).filter(|i| a.2[*i] != b.2[*i]).collect();
    let bufs: Vec<usize> = (0..BINDINGS).filter(|i| a.1[*i] != b.1[*i]).collect();
    if score_parts(a, b, name) {
        return Some(SameStage::Disjoint);
    }
    let declared = MATRIX_SEGMENT_KERNELS
        .iter()
        .any(|(prefix, _)| name.starts_with(prefix));
    (declared
        && pcs.iter().all(|w| SEGMENT_WORDS.contains(w))
        && bufs.iter().all(|b| *b == SEGMENT_BINDING))
    .then_some(SameStage::Segments)
}

/// The follower of one recorded sequence.
#[derive(Debug, Default)]
pub struct Checker {
    written: Vec<Touch>,
    read: Vec<Touch>,
    /// Hazards found: a read of what an earlier command wrote, with no
    /// barrier in between.
    pub found: Vec<String>,
    /// Writes into words an earlier command read or wrote, with no barrier in between.
    pub overwrites: Vec<String>,
    /// Pairs of kernels of which one writes a buffer the other uses, with no barrier in between
    /// and unknown ranges.
    pub unknown: BTreeSet<String>,
    /// Reads of what an earlier dispatch of the same stage wrote, excused by
    /// [`same_stage`] (listed for reports).
    pub excused: Vec<String>,
    /// Leaves `excused` empty: it has millions of entries over all settings, and refusing does not
    /// need it.
    pub quiet: bool,
}

fn key_of(cmd: &Cmd) -> Option<DispatchKey> {
    match cmd {
        Cmd::Dispatch {
            pipeline,
            buffers,
            pc,
            ..
        } => Some((*pipeline, *buffers, *pc)),
        _ => None,
    }
}

fn overlaps(t: &Touch, buffer: BufferId, lo: u64, hi: u64) -> bool {
    t.buffer == buffer && lo < t.hi && t.lo < hi
}

impl Checker {
    /// A check from the start of a sequence; `quiet` as the field.
    pub fn new(quiet: bool) -> Checker {
        Checker {
            quiet,
            ..Checker::default()
        }
    }

    /// Marks the end of a submission the caller waits for before it submits
    /// the next one: everything before it is complete.
    pub fn submission_waited(&mut self) {
        self.written.clear();
        self.read.clear();
    }

    /// Follows one command of submission `sub`, command `idx`; `access`
    /// gives the bindings of a pipeline, `name` its name for reports.
    pub fn command(
        &mut self,
        sub: usize,
        idx: usize,
        cmd: &Cmd,
        access: &dyn Fn(PipelineId) -> [Access; BINDINGS],
        name: &dyn Fn(PipelineId) -> String,
    ) {
        let mut reads: Vec<(BufferId, u64, u64, Range)> = Vec::new();
        let mut writes: Vec<(BufferId, u64, u64, Range)> = Vec::new();
        let bytes = |from: u64, size: u64| Range::Words([Span::bytes(from, from + size)].into());
        let mine = key_of(cmd);
        let what = match cmd {
            Cmd::Barrier => {
                self.written.clear();
                self.read.clear();
                return;
            }
            // Timestamps touch no buffer (their pool is reset at the start).
            Cmd::ResetTimestamps { .. } | Cmd::Timestamp { .. } => return,
            Cmd::Dispatch {
                pipeline,
                buffers,
                grid,
                pc,
            } => {
                let acc = access(*pipeline);
                let mut ranges = hazard_ranges::of(&name(*pipeline), pc);
                for (i, (b, a)) in buffers.iter().zip(acc).enumerate() {
                    let used = ranges.as_mut().map(|r| std::mem::take(&mut r[i]));
                    let (read, written) = match used {
                        Some(u) => (Range::of(u.read), Range::of(u.written)),
                        None => (Range::Unknown, Range::Unknown),
                    };
                    if a.read {
                        reads.push((*b, 0, u64::MAX, read));
                    }
                    if a.write {
                        writes.push((*b, 0, u64::MAX, written));
                    }
                }
                if let GridSrc::Indirect { buffer, offset } = grid {
                    reads.push((*buffer, *offset, offset + 12, bytes(*offset, 12)));
                }
                What::Dispatch(*pipeline)
            }
            Cmd::Fill {
                buffer,
                offset,
                bytes: size,
                ..
            } => {
                writes.push((*buffer, *offset, offset + size, bytes(*offset, *size)));
                What::Other(format!("fill of buffer {} [{offset}+{size}]", buffer.0).into())
            }
            Cmd::Copy {
                src,
                src_offset,
                dst,
                dst_offset,
                bytes: size,
            } => {
                let (from, to) = (bytes(*src_offset, *size), bytes(*dst_offset, *size));
                reads.push((*src, *src_offset, src_offset + size, from));
                writes.push((*dst, *dst_offset, dst_offset + size, to));
                What::Other(
                    format!(
                        "copy of buffer {} [{src_offset}+{size}] to buffer {} [{dst_offset}]",
                        src.0, dst.0
                    )
                    .into(),
                )
            }
        };
        let excuse = |t: &Touch| match (&mine, &t.cmd) {
            // The most frequent case by far, and the one that needs no names.
            (Some(a), Some(b)) if pieces(a, b) => Some(SameStage::Pieces),
            (Some(a), Some(b)) => same_stage(a, b, &name(a.0)).or_else(|| {
                let names = [&*name(a.0), &*name(b.0)];
                (disjoint_products(a, b, names)
                    || products_apart(a, b, names)
                    || experts_apart(a, b, names)
                    || tiles_shared_out(a, b, names)
                    || draft_vectors_apart(a, b, names[0])
                    || crate::prefill::gdplag::apart(a, b, names))
                .then_some(SameStage::Disjoint)
            }),
            _ => None,
        };
        for (b, lo, hi, _) in &reads {
            for t in self.written.iter().filter(|t| overlaps(t, *b, *lo, *hi)) {
                match excuse(t) {
                    None => {
                        self.found.push(format!(
                            "submission {sub}, command {idx}: {} reads buffer {} written by {} without a barrier in between",
                            what.text(name),
                            b.0,
                            t.by.text(name)
                        ));
                        break;
                    }
                    Some(_) if self.quiet => {}
                    Some(kind) => self.excused.push(format!(
                        "{} reads buffer {} written by {} ({kind:?})",
                        what.text(name),
                        b.0,
                        t.by.text(name)
                    )),
                }
            }
        }
        for (b, lo, hi, range) in &writes {
            let earlier = self.read.iter().map(|t| (t, "read"));
            let earlier = earlier.chain(self.written.iter().map(|t| (t, "written")));
            for (t, how) in earlier.filter(|(t, _)| overlaps(t, *b, *lo, *hi)) {
                // By far the most frequent case first: it needs no names.
                if matches!((&mine, &t.cmd), (Some(a), Some(b)) if pieces(a, b)) {
                    continue;
                }
                // Fills and copies of two submissions: the barrier in front of every submission is
                // between them. Kernels are compared all the same, because where a program is cut
                // into submissions depends on the budget.
                if mine.is_none() && t.cmd.is_none() && t.by.submission != sub {
                    continue;
                }
                let meets = range.meets(&t.range);
                if meets == Some(false) || excuse(t).is_some() {
                    continue;
                }
                if meets.is_none() {
                    let of = |w: &What| match w {
                        What::Dispatch(p) => name(*p),
                        What::Other(_) => "a fill or copy".into(),
                    };
                    self.unknown
                        .insert(format!("{} behind {}", of(&what), of(&t.by.what)));
                    continue;
                }
                self.overwrites.push(format!(
                    "submission {sub}, command {idx}: {} writes buffer {} ({}) {how} by {} ({}) without a barrier in between",
                    what.text(name),
                    b.0,
                    range.text(),
                    t.by.text(name),
                    t.range.text()
                ));
                break;
            }
        }
        let by = By {
            submission: sub,
            command: idx,
            what,
        };
        for (buffer, lo, hi, range) in reads {
            self.read.push(Touch {
                buffer,
                lo,
                hi,
                by: by.clone(),
                cmd: mine,
                range,
            });
        }
        for (buffer, lo, hi, range) in writes {
            self.written.push(Touch {
                buffer,
                lo,
                hi,
                by: by.clone(),
                cmd: mine,
                range,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A module by hand: binding 1 loaded, binding 2 stored, binding 3
    /// declared and unused.
    fn module() -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
        let mut ins = |op: u32, args: &[u32]| {
            w.push(((args.len() as u32 + 1) << 16) | op);
            w.extend_from_slice(args);
        };
        ins(OP_DECORATE, &[10, DECORATION_SET, 0]);
        ins(OP_DECORATE, &[10, DECORATION_BINDING, 1]);
        ins(OP_DECORATE, &[11, DECORATION_SET, 0]);
        ins(OP_DECORATE, &[11, DECORATION_BINDING, 2]);
        ins(OP_DECORATE, &[12, DECORATION_SET, 0]);
        ins(OP_DECORATE, &[12, DECORATION_BINDING, 3]);
        ins(OP_VARIABLE, &[1, 10, STORAGE_BUFFER]);
        ins(OP_VARIABLE, &[1, 11, STORAGE_BUFFER]);
        ins(OP_VARIABLE, &[1, 12, STORAGE_BUFFER]);
        ins(OP_ACCESS_CHAIN, &[2, 20, 10, 5]);
        ins(OP_LOAD, &[3, 21, 20]);
        ins(OP_ACCESS_CHAIN, &[2, 22, 11, 5]);
        ins(OP_STORE, &[22, 21]);
        w
    }

    #[test]
    fn bindings_are_read_from_loads_and_stores() {
        let a = spirv_access(&module());
        assert_eq!(
            a[1],
            Access {
                read: true,
                write: false
            }
        );
        assert_eq!(
            a[2],
            Access {
                read: false,
                write: true
            }
        );
        assert_eq!(a[3], Access::default());
        assert_eq!(a[0], Access::default());
        // The matrix instructions load and store too.
        let mut m = module();
        m.extend([(5 << 16) | OP_COOPERATIVE_MATRIX_LOAD, 3, 30, 22, 0]);
        m.extend([(4 << 16) | OP_COOPERATIVE_MATRIX_STORE, 20, 30, 0]);
        let both = Access {
            read: true,
            write: true,
        };
        assert_eq!(spirv_access(&m)[1..3], [both, both]);
        // What a stand-in declares is what is read from it.
        let mut stand_in = crate::device::EMPTY_KERNEL.to_vec();
        assert_eq!(spirv_access(&stand_in), [Access::default(); BINDINGS]);
        declare(&mut stand_in, &a);
        assert_eq!(spirv_access(&stand_in), a);
        // Not SPIR-V: everything counts.
        assert!(spirv_access(&[1, 2, 3]).iter().all(|a| a.read && a.write));
    }

    #[test]
    fn bindings_of_a_compiled_shader() {
        let mut c = crate::compile::Compiler::new(None);
        if !c.glslc_available() {
            eprintln!("SKIP bindings_of_a_compiled_shader: no `glslc`");
            return;
        }
        let src = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 1) readonly buffer A { float a[]; };
layout(std430, set = 0, binding = 2) buffer B { float b[]; };
layout(std430, set = 0, binding = 3) buffer C { uint c[]; };
layout(std430, set = 0, binding = 4) buffer D { float d[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    b[i] = a[i] * 2.0;
    atomicAdd(c[0], 1u);
}
"#;
        let a = spirv_access(&c.spirv(src).expect("compile"));
        assert_eq!(
            a[1],
            Access {
                read: true,
                write: false
            }
        );
        assert_eq!(
            a[2],
            Access {
                read: false,
                write: true
            }
        );
        assert_eq!(
            a[3],
            Access {
                read: true,
                write: true
            }
        );
        assert_eq!(a[4], Access::default());
    }

    #[test]
    fn the_device_refuses_a_read_after_a_write_without_a_barrier() {
        if !enabled() || report_only() {
            eprintln!("SKIP: {CHECK_ENV} switches the check off");
            return;
        }
        let mut c = crate::compile::Compiler::new(None);
        let mut gpu = match crate::device::Gpu::new(crate::device::DeviceConfig::for_test(1 << 20))
        {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no usable Vulkan device ({e})");
                return;
            }
        };
        if !c.glslc_available() {
            eprintln!("SKIP: no `glslc`");
            return;
        }
        let src = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 1) readonly buffer A { float a[]; };
layout(std430, set = 0, binding = 2) writeonly buffer B { float b[]; };
void main() { uint i = gl_GlobalInvocationID.x; b[i] = a[i] + 1.0; }
"#;
        // Two kernels: the same kernel twice counts as two parts of one stage.
        let p = gpu
            .pipeline("hazard-test", &c.spirv(src).expect("compile"))
            .expect("pipeline");
        let src2 = src.replace("+ 1.0", "+ 2.0");
        let q = gpu
            .pipeline("hazard-test-2", &c.spirv(&src2).expect("compile"))
            .expect("pipeline");
        let bufs: Vec<BufferId> = (0..3)
            .map(|_| gpu.create_buffer(256).expect("buffer"))
            .collect();
        let step = |from: BufferId, to: BufferId| {
            let mut b = [from; BINDINGS];
            b[1] = from;
            b[2] = to;
            Cmd::Dispatch {
                pipeline: if from == bufs[0] { p } else { q },
                buffers: b,
                pc: [0; PC_WORDS],
                grid: GridSrc::Fixed([1, 1, 1]),
            }
        };
        // x -> y, then y -> z: the second reads what the first wrote.
        let (x, y, z) = (bufs[0], bufs[1], bufs[2]);
        let e = gpu.record(&[vec![step(x, y), step(y, z)]]).unwrap_err();
        assert!(e.to_string().contains("missing barrier"), "{e}");
        // In two submissions of one sequence (a batched replay): refused too.
        assert!(gpu.record(&[vec![step(x, y)], vec![step(y, z)]]).is_err());
        // With a barrier, and when every submission is waited for: accepted.
        let rec = gpu
            .record(&[vec![step(x, y), Cmd::Barrier, step(y, z)]])
            .expect("with a barrier");
        gpu.free_recorded(rec);
        gpu.run_once(&[vec![step(x, y)], vec![step(y, z)]])
            .expect("waited submissions");
        for b in bufs {
            gpu.destroy_buffer(b);
        }
    }

    fn dispatch(p: u32, bufs: [u32; BINDINGS]) -> Cmd {
        Cmd::Dispatch {
            pipeline: PipelineId(p),
            buffers: bufs.map(BufferId),
            pc: [0; PC_WORDS],
            grid: GridSrc::Fixed([1, 1, 1]),
        }
    }

    #[test]
    fn a_read_after_a_write_needs_a_barrier() {
        let acc = |_: PipelineId| spirv_access(&module());
        let name = |p: PipelineId| format!("k{}", p.0);
        let mut b = [0u32; BINDINGS];
        b[1] = 7; // read
        b[2] = 8; // written
        let mut c = [0u32; BINDINGS];
        c[1] = 8; // reads what the first wrote
        c[2] = 9;
        // Without a barrier: reported, also across submissions.
        let mut k = Checker::default();
        k.command(0, 0, &dispatch(1, b), &acc, &name);
        k.command(1, 0, &dispatch(2, c), &acc, &name);
        assert_eq!(k.found.len(), 1, "{:?}", k.found);
        assert!(k.found[0].contains("`k2` reads buffer 8 written by dispatch `k1`"));
        // The short way finds the same.
        let mut q = Checker::new(true);
        q.command(0, 0, &dispatch(1, b), &acc, &name);
        q.command(1, 0, &dispatch(2, c), &acc, &name);
        assert_eq!(q.found, k.found);
        // With a barrier: nothing.
        let mut k = Checker::default();
        k.command(0, 0, &dispatch(1, b), &acc, &name);
        k.command(0, 1, &Cmd::Barrier, &acc, &name);
        k.command(0, 2, &dispatch(2, c), &acc, &name);
        assert!(k.found.is_empty());
        // Fills and copies count with their ranges.
        let mut k = Checker::default();
        let fill = Cmd::Fill {
            buffer: BufferId(8),
            offset: 0,
            bytes: 16,
            value: 0,
        };
        let copy = |o: u64| Cmd::Copy {
            src: BufferId(8),
            src_offset: o,
            dst: BufferId(9),
            dst_offset: 0,
            bytes: 16,
        };
        k.command(0, 0, &fill, &acc, &name);
        k.command(0, 1, &copy(16), &acc, &name);
        assert!(k.found.is_empty());
        k.command(0, 2, &copy(8), &acc, &name);
        assert_eq!(k.found.len(), 1);
    }

    #[test]
    fn parts_of_one_stage_and_waited_submissions_are_not_reported() {
        let acc = |_: PipelineId| {
            let mut a = [Access::default(); BINDINGS];
            a[1] = Access {
                read: true,
                write: true,
            };
            a
        };
        let name = |p: PipelineId| format!("k{}", p.0);
        let mut bufs = [0u32; BINDINGS];
        bufs[1] = 8;
        let part = |slot: u32, unit: u32, other: u32| {
            let mut pc = [0u32; PC_WORDS];
            pc[0] = slot;
            pc[PC_WORDS - 1] = unit;
            pc[3] = other;
            Cmd::Dispatch {
                pipeline: PipelineId(1),
                buffers: bufs.map(BufferId),
                pc,
                grid: GridSrc::Fixed([1, 1, 1]),
            }
        };
        let mut k = Checker::default();
        k.command(0, 0, &part(0, 0, 5), &acc, &name);
        k.command(0, 1, &part(1, 40, 5), &acc, &name);
        assert!(k.found.is_empty() && k.overwrites.is_empty());
        // Another kernel reading what they wrote: reported.
        let mut other = part(2, 0, 6);
        if let Cmd::Dispatch { pipeline, .. } = &mut other {
            *pipeline = PipelineId(2);
        }
        k.command(0, 2, &other, &acc, &name);
        assert_eq!(k.found.len(), 1);
        // The same kernel with another push constant (a chain, not a piece):
        // reported.
        let mut k = Checker::default();
        k.command(0, 0, &part(0, 0, 5), &acc, &name);
        k.command(0, 1, &part(1, 0, 6), &acc, &name);
        assert_eq!(k.found.len(), 1, "{:?}", k.found);
        // A wait after a submission completes everything before it.
        let mut k = Checker::default();
        k.command(0, 0, &part(0, 0, 5), &acc, &name);
        k.submission_waited();
        k.command(1, 0, &other, &acc, &name);
        assert!(k.found.is_empty());
    }

    #[test]
    fn segments_of_one_matrix_only_for_declared_kernels() {
        let acc = |_: PipelineId| {
            let mut a = [Access::default(); BINDINGS];
            a[1] = Access {
                read: true,
                write: false,
            };
            a[2] = Access {
                read: true,
                write: false,
            };
            a[3] = Access {
                read: true,
                write: true,
            };
            a
        };
        // `x` and `y` in one work buffer 9; the weights in chunk 7 or 8.
        let seg = |chunk: u32, first_row: u32, x_base: u32| {
            let mut pc = [0u32; PC_WORDS];
            pc[1] = 64;
            pc[2] = first_row * 16;
            pc[4] = x_base;
            pc[6] = 4096;
            pc[8] = first_row;
            let mut buffers = [BufferId(9); BINDINGS];
            buffers[0] = BufferId(0);
            buffers[1] = BufferId(chunk);
            Cmd::Dispatch {
                pipeline: PipelineId(3),
                buffers,
                pc,
                grid: GridSrc::Fixed([1, 1, 1]),
            }
        };
        for (kernel, declared) in [("dense/bf16/c32", true), ("attn-chunk/x", false)] {
            let name = |_: PipelineId| kernel.to_string();
            let mut k = Checker::default();
            k.command(0, 0, &seg(7, 0, 0), &acc, &name);
            k.command(0, 1, &seg(8, 64, 0), &acc, &name);
            assert_eq!(k.found.is_empty(), declared, "{kernel}: {:?}", k.found);
            // Another input base: a chain of the same kernel, always reported.
            let mut k = Checker::default();
            k.command(0, 0, &seg(7, 0, 0), &acc, &name);
            k.command(0, 1, &seg(8, 64, 4096), &acc, &name);
            assert!(!k.found.is_empty(), "{kernel}");
        }
    }

    /// A write into words an earlier command uses is refused, one beside them is not, and a kernel
    /// nobody listed is named.
    #[test]
    fn writes_are_judged_by_their_ranges() {
        const EXPERTS: &str = "expert-pair/128/prefetch/dg2/r4/live-4/x2";
        const ACT: &str = "trunk-prod/i5-e4m4/c3072/r8/x/strict/act-41800000/tile";
        let access = |p: PipelineId| {
            let mut a = [Access::default(); BINDINGS];
            // The experts read the work buffer, the product writes it.
            (a[2].read, a[3].write) = (p.0 == 1, p.0 != 1);
            a
        };
        let work = |p: u32, words: &[(usize, u32)]| {
            let mut pc = [0u32; PC_WORDS];
            for (i, w) in words {
                pc[*i] = *w;
            }
            Cmd::Dispatch {
                pipeline: PipelineId(p),
                buffers: [BufferId(7); BINDINGS],
                pc,
                grid: GridSrc::Fixed([1, 1, 1]),
            }
        };
        // As in a pass of eight rows: latent inputs from word 382208, 512 of 1280 words before each.
        let experts = work(1, &[(4, 382_208), (5, 1280)]);
        let check = |second: &str, base: u32| {
            let name = |p: PipelineId| [EXPERTS, second][p.0 as usize - 1].to_string();
            let mut k = Checker::new(true);
            k.command(0, 0, &experts, &access, &name);
            let act = work(2, &[(1, 512), (6, base), (7, 1280)]);
            k.command(0, 1, &act, &access, &name);
            assert!(k.found.is_empty());
            (k.overwrites.len(), k.unknown.len())
        };
        assert_eq!(check(ACT, 258_816), (0, 0));
        assert_eq!(check(ACT, 382_208 - 512), (0, 0));
        assert_eq!(check(ACT, 382_208 - 511), (1, 0));
        // The last word of the last row.
        assert_eq!(check(ACT, 382_208 + 7 * 1280 + 767), (1, 0));
        assert_eq!(check(ACT, 382_208 + 7 * 1280 + 768), (0, 0));
        assert_eq!(check("other", 258_816), (0, 1));
    }

    /// The same fill twice: in one submission nothing orders the two, in two the barrier in front
    /// of the second does. A kernel that writes there is refused in both.
    #[test]
    fn fills_of_two_submissions_are_ordered() {
        let acc = |_: PipelineId| {
            let mut a = [Access::default(); BINDINGS];
            a[3].write = true;
            a
        };
        let name = |_: PipelineId| "gdp-quad/r8/e3727c5ac".to_string();
        let fill = Cmd::Fill {
            buffer: BufferId(8),
            offset: 0,
            bytes: 4096,
            value: 0,
        };
        let count = |second: &Cmd, submission: usize| {
            let mut k = Checker::new(true);
            k.command(0, 0, &fill, &acc, &name);
            k.command(submission, 1, second, &acc, &name);
            k.overwrites.len()
        };
        assert_eq!((count(&fill, 0), count(&fill, 1)), (1, 0));
        let kernel = dispatch(1, [8; BINDINGS]);
        assert_eq!((count(&kernel, 0), count(&kernel, 1)), (1, 1));
    }

    /// The small tiles of the prompt path beside the pair that leaves them out.
    #[test]
    fn small_tiles_go_with_a_pair_that_leaves_them_out() {
        let key = |p: u32, word: usize| -> DispatchKey {
            let mut pc = [5u32; PC_WORDS];
            (pc[0], pc[UNIT_OFFSET_WORD]) = (p, 9 * p);
            pc[word] += p;
            (PipelineId(p), [BufferId(7); BINDINGS], pc)
        };
        let small = "pf16/small8/up/t64-dg2";
        let pair = "pf16/pair/h128v/up/t64-dg2/over8";
        let ok = |names, word| tiles_shared_out(&key(0, word), &key(1, word), names);
        assert!(ok([small, pair], 0) && ok([pair, small], 0));
        assert!(!ok([small, pair], 3), "other tiles");
        assert!(!ok([small, "pf16/pair/h128v/up/t64-dg2"], 0));
        assert!(!ok([small, "pf16/pair/h128v/down/t64-dg2/over8"], 0));
    }

    /// Gate and latent input of one block: neighbouring ranges of the same
    /// output rows. Any overlap, with each other or with the input, is no
    /// excuse.
    #[test]
    fn products_into_disjoint_ranges_are_excused() {
        let names = [
            "trunk-prod/i8-e4m4/c3072/r2/x/strict/store/mirror",
            "trunk-prod/i5-e4m4/c3072/r2/x/strict/store/tile2",
        ];
        let key = |p: u32, rows: u32, y: u32| -> DispatchKey {
            let mut pc = [0u32; PC_WORDS];
            pc[1] = rows;
            (pc[4], pc[5], pc[6], pc[7]) = (100_000, 3072, y, 1280);
            (PipelineId(p), [BufferId(7); BINDINGS], pc)
        };
        let gate = key(0, 512, 0);
        assert!(disjoint_products(&gate, &key(1, 768, 512), names));
        // One row further down, over the edge of the row, into the input.
        assert!(!disjoint_products(&gate, &key(1, 768, 511), names));
        assert!(!disjoint_products(&gate, &key(1, 769, 512), names));
        assert!(!disjoint_products(
            &key(0, 512, 99_000),
            &key(1, 768, 99_512),
            names
        ));
        let mut other = key(1, 768, 512);
        other.2[7] = 1284;
        assert!(!disjoint_products(&gate, &other, names));
        assert!(!disjoint_products(
            &gate,
            &key(1, 768, 512),
            [names[0], "trunk-prod/i5-e4m4/c3072/r2/x/strict/write/tile2"]
        ));
        // The width of the input counts: here only a wider one reaches into the output.
        let wide = [
            "trunk-prod/i8-e4m4/c4096/r2/x/strict/store/mirror",
            "trunk-prod/i5-e4m4/c4096/r2/x/strict/store/tile2",
        ];
        let near = |y: u32| key(1, 768, 100_000 + 7 * 3072 + 3072 + y);
        let first = key(0, 512, 100_000 + 7 * 3072 + 3072);
        assert!(disjoint_products(&first, &near(512), names));
        assert!(!disjoint_products(&first, &near(512), wide));
        assert!(!disjoint_products(&first, &near(512), [names[0], wide[1]]));
    }

    /// Products with inputs and strides of their own, as in the draft block.
    #[test]
    fn products_with_ranges_apart_are_excused() {
        let names = [
            "dense/i5-e4m4/c768/r1/strict",
            "trunk-prod/i5-e4m4/c4096/r1/strict/store/tile2",
        ];
        let key = |x: (u32, u32), y: (u32, u32), rows: u32| -> DispatchKey {
            let mut pc = [0u32; PC_WORDS];
            pc[1] = rows;
            (pc[4], pc[5], pc[6], pc[7]) = (x.0, x.1, y.0, y.1);
            (PipelineId(rows), [BufferId(7); BINDINGS], pc)
        };
        // [0, 6144) -> [50_000, 74_576) and [6144, 38_912) -> [74_576, 99_152).
        let up = key((0, 768), (50_000, 3072), 3072);
        let w2 = |x, y| key((x, 4096), (y, 3072), 3072);
        assert!(products_apart(&up, &w2(6144, 74_576), names));
        // Into the output, the input, and out of the output of the other.
        assert!(!products_apart(&up, &w2(6144, 74_575), names));
        assert!(!products_apart(&up, &w2(6143, 0), names));
        assert!(!products_apart(&up, &w2(49_000, 74_576), names));
        // The epilogue that writes the streams has ranges this rule does not know.
        let write = "trunk-prod/i5-e4m4/c4096/r1/strict/writeadd-s3/tile2";
        assert!(!products_apart(&up, &w2(6144, 74_576), [names[0], write]));
        let mode = |m: u32| {
            let mut k = up;
            k.2[1] = m;
            k
        };
        assert!(draft_vectors_apart(&mode(4), &mode(3), "mtp-vec/x"));
        assert!(!draft_vectors_apart(&mode(2), &mode(3), "mtp-vec/x"));
    }

    /// The projections of a mixer beside the router product of the block behind it: apart by
    /// their ranges, and never two projections, which may move the same window.
    #[test]
    fn projections_beside_a_router_are_excused_by_their_ranges() {
        let key = |p: u32, rows: u32, input: u32, output: u32, stride: u32| {
            let mut pc = [0; PC_WORDS];
            (pc[1], pc[4], pc[5], pc[6], pc[7]) = (rows, input, 3072, output, stride);
            let mut buffers = [BufferId(0); BINDINGS];
            buffers[POOL_BINDING] = BufferId(7);
            (PipelineId(p), buffers, pc) as DispatchKey
        };
        let product = "trunk-prod/i8-e4m4/c3072/r8/strict/store/tile-g4";
        let rows = crate::trunk::MAX_STAGE;
        let input = 3072 * rows;
        // Router: reads [0, input), writes behind both inputs. Projections: read the second input.
        let router = key(1, 512, 0, 2 * input, 1280);
        let behind = 2 * input + (rows - 1) * 1280 + 512;
        for projections in [
            "trunk-prod/i5-e4m4/c3072/r8/strict/conv-c16896-k4/tile-g4",
            "mixer-input/r8/g8-p4/stricttrue/i5-d5",
            "mixer-input/r8/g8-p4/stricttrue",
        ] {
            let names = [product, projections];
            assert!(products_apart(
                &router,
                &key(2, 18_528, input, behind, 18_528),
                names
            ));
            assert!(!products_apart(
                &router,
                &key(2, 18_528, input, behind - 1, 18_528),
                names
            ));
            assert!(!products_apart(
                &router,
                &key(2, 18_528, 2 * input, behind, 18_528),
                names
            ));
            // A product that reads or writes the state pool may meet the window.
            for binding in [2, 3] {
                let mut other = router;
                other.1[binding] = BufferId(7);
                let conv = key(2, 18_528, input, behind, 18_528);
                assert!(!products_apart(&other, &conv, names));
                assert!(!products_apart(&conv, &other, [names[1], names[0]]));
            }
            let two = [names[1], names[1]];
            assert!(!products_apart(
                &router,
                &key(2, 18_528, input, behind, 18_528),
                two
            ));
        }
        // With the shortcut products in it the tile writes more than these ranges say.
        let good = key(2, 18_528, input, behind, 18_528);
        let joined = "mixer-input/r8/g8-p4-joined/stricttrue/i5-d8";
        assert!(!products_apart(&router, &good, [product, joined]));
    }

    /// The experts beside the projections of a mixer, in both orders: excused by ranges and
    /// buffers, and by nothing less.
    #[test]
    fn experts_beside_projections_are_excused_by_their_ranges() {
        let key = |p: u32, buffers: [u32; 5], words: &[(usize, u32)]| -> DispatchKey {
            let mut b = [BufferId(0); BINDINGS];
            for (to, id) in b[1..].iter_mut().zip(buffers) {
                *to = BufferId(id);
            }
            let mut pc = [0; PC_WORDS];
            for (i, w) in words {
                pc[*i] = *w;
            }
            (PipelineId(p), b, pc)
        };
        // Work buffer 9. Projections write 8 rows of 18,528 words, the latent input lies behind.
        let end = 8 * 18_528;
        let conv = |out: u32| {
            let words = [(1, 18_528), (4, 900_000), (5, 3072), (6, out), (7, 18_528)];
            key(1, [1, 9, 9, 4, 5], &words)
        };
        let latent = |at: u32| key(2, [2, 9, 6, 7, 8], &[(4, at), (5, 1280)]);
        let tile = "mixer-input/r8/g8-p4/stricttrue";
        let expert = "expert-pair/128/prefetch/dg2/r4/live-4/x2";
        let both = |c: &DispatchKey, e: &DispatchKey, names: [&str; 2]| {
            let there = experts_apart(c, e, names);
            assert_eq!(there, experts_apart(e, c, [names[1], names[0]]));
            there
        };
        for name in [tile, "trunk-prod/i5-e4m4/c3072/r8/strict/conv-c16896-k4/x"] {
            assert!(both(&conv(0), &latent(end), [name, expert]));
            assert!(!both(&conv(0), &latent(end - 1), [name, expert]));
            // The latent input in front: seven strides and one row of it.
            let front = 7 * 1280 + 768;
            assert!(both(&conv(front), &latent(0), [name, expert]));
            assert!(!both(&conv(front - 1), &latent(0), [name, expert]));
        }
        // Other kernels have ranges this rule does not know.
        let good = (conv(0), latent(end));
        for names in [
            ["mixer-input/r8/g8-p4-joined/stricttrue", expert],
            [tile, "expert-down/l768-h4096-k10/r8/ls32/skip/strict"],
            [tile, tile],
            [expert, expert],
        ] {
            assert!(!both(&good.0, &good.1, names), "{names:?}");
        }
        // Outputs and masks of the experts nowhere in the projections, the state pool and the
        // work buffer nowhere in the experts but as their input.
        for (binding, theirs) in [
            (3, 1),
            (3, 4),
            (4, 2),
            (4, 5),
            (1, 5),
            (2, 5),
            (5, 5),
            (5, 3),
        ] {
            let mut e = good.1;
            e.1[binding] = good.0.1[theirs];
            assert!(!both(&good.0, &e, [tile, expert]), "{binding} {theirs}");
        }
    }

    /// What the rule above takes for granted about the kernel of the experts.
    #[test]
    fn the_experts_write_their_outputs_and_masks_only() {
        let shape = crate::kernelgen::ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let k = crate::choice_expert::pair::joined_wide(shape).unwrap();
        assert!(k.id.starts_with("expert-pair/"));
        for line in (k.glsl.lines()).filter(|l| l.contains("binding =") && l.contains("buffer")) {
            let after = line.split("binding = ").nth(1).unwrap();
            let binding: u32 = after.split(')').next().unwrap().trim().parse().unwrap();
            let writes = !line.contains("readonly");
            assert_eq!(writes, matches!(binding, 3 | 4), "{line}");
        }
    }

    #[test]
    fn scores_of_two_buffers_are_excused() {
        let mut a: DispatchKey = (PipelineId(0), [BufferId(1); BINDINGS], [0; PC_WORDS]);
        let mut b = a;
        a.1[SEGMENT_BINDING] = BufferId(2);
        (b.2[1], b.2[2]) = (64, 1);
        assert_eq!(same_stage(&a, &b, "idx-score/x"), Some(SameStage::Disjoint));
        assert_eq!(same_stage(&a, &b, "idx-hist/x"), None);
        b.1[4] = BufferId(9);
        assert_eq!(same_stage(&a, &b, "idx-score/x"), None);
    }
}
