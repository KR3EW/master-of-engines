//! `direct_kv`: keys and values of earlier positions from their pages straight into the packed
//! records of the attention.
//!
//! Without it every chunk copies all earlier `f32` records of a layer into the mirror, and the
//! packing kernel is the only one that reads them there. Here that kernel reads the pages: one
//! dispatch per stretch of records that lie one behind the other, and one more for the rows of the
//! chunk, which are in the mirror as ever. The rounding is the same function, so the packed records
//! are the same bits. The keys of the indexer keep going through the mirror.
//!
//! A chunk this does not fit goes through the mirror as a whole and says why ([`Fallback`]).

use super::{DENSE_WHX, F2H, Products, header};
use crate::device::{BINDINGS, BufferId, PC_WORDS, PipelineId};
use crate::error::{Error, Result};
use crate::kernelgen::def;
use crate::kvstore::StorePrecision;
use crate::prefill::PageRun;
use crate::prefill::ops::{Cut, Live, PfCost, Piece, work};
use crate::seq::Stage;

/// Positions per unit, and lanes per workgroup.
const UNIT_ROWS: u32 = 16;
const LANES: u32 = 256;
/// Most stretches of a layer. Each is a dispatch with descriptors of its own; more than these
/// say that the pages lie scattered, and then the copies stay.
pub const MAX_RUNS: usize = 64;
/// Ends of the labels of the two kinds of dispatches.
pub const PAGES: &str = " pack-kv pages";
/// See [`PAGES`].
pub const NEW: &str = " pack-kv new";

/// Why a chunk took the copies although `direct_kv` is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fallback {
    /// The pages hold another format than `f32`.
    Format,
    /// The path keeps copies for a check, which reads the mirror.
    Audit,
    /// Rows of several conversations share the chunk.
    Parts,
    /// The pages do not hold every position from 0 on, each once and in order.
    Gap,
    /// More than [`MAX_RUNS`] stretches.
    Scattered,
    /// A stretch ends beyond its buffer or beyond what 32 bits address.
    Range,
}

impl Fallback {
    /// Name in reports.
    pub fn name(self) -> &'static str {
        match self {
            Fallback::Format => "format",
            Fallback::Audit => "audit",
            Fallback::Parts => "parts",
            Fallback::Gap => "gap",
            Fallback::Scattered => "scattered",
            Fallback::Range => "range",
        }
    }
}

/// `rows` records that lie one behind the other.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Run {
    /// Buffer of the records and word of the first one.
    pub buffer: BufferId,
    /// See `buffer`.
    pub word: u32,
    /// Position of the first record.
    pub first: u32,
    /// Records.
    pub rows: u32,
}

/// What a chunk did with `direct_kv` on, counted from the commands planned for it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Done {
    /// Dispatches that packed records from pages.
    pub runs: u32,
    /// Records they packed, over all layers.
    pub rows: u64,
    /// Records the same kernel packed from the mirror: the rows of the chunk, or all of them
    /// after copies.
    pub mirror_rows: u64,
    /// Bytes of keys and values copied from pages into the mirror.
    pub copied_bytes: u64,
    /// Bytes of them written back from the mirror to pages, also for the draft layer.
    pub saved_bytes: u64,
    /// Why the chunk took the copies.
    pub fallback: Option<Fallback>,
}

impl Done {
    /// As JSON.
    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "page_dispatches": self.runs,
            "page_rows": self.rows,
            "mirror_rows": self.mirror_rows,
            "kv_bytes_copied": self.copied_bytes,
            "kv_bytes_written_back": self.saved_bytes,
            "fallback": self.fallback.map(Fallback::name),
        })
    }
}

/// The stretches that hold the positions `0..base`. `words` is the length of a record, `bytes`
/// the size of a buffer.
pub fn stretches(
    pages: &[PageRun],
    base: u64,
    words: u32,
    bytes: impl Fn(BufferId) -> Option<u64>,
) -> std::result::Result<Vec<Run>, Fallback> {
    let mut out: Vec<Run> = Vec::new();
    let mut at = 0u64;
    for p in pages {
        if p.first != at || p.count == 0 {
            return Err(Fallback::Gap);
        }
        at = at.checked_add(p.count).ok_or(Fallback::Range)?;
        let (buffer, word) = p.kv;
        let end = p
            .count
            .checked_mul(u64::from(words))
            .and_then(|n| n.checked_add(word))
            .filter(|end| u32::try_from(*end).is_ok());
        let size = bytes(buffer).ok_or(Fallback::Range)?;
        if at > base || end.is_none_or(|end| end > size / 4) {
            return Err(if at > base {
                Fallback::Gap
            } else {
                Fallback::Range
            });
        }
        let narrow = |v: u64| u32::try_from(v).map_err(|_| Fallback::Range);
        let run = Run {
            buffer,
            word: narrow(word)?,
            first: narrow(p.first)?,
            rows: narrow(p.count)?,
        };
        match out.last_mut() {
            Some(l) if l.buffer == buffer && l.word + l.rows * words == run.word => {
                l.rows += run.rows;
            }
            _ => out.push(run),
        }
    }
    if at != base {
        return Err(Fallback::Gap);
    }
    if out.len() > MAX_RUNS {
        return Err(Fallback::Scattered);
    }
    Ok(out)
}

/// Why a path takes the copies whatever the chunk: `format` of its pages, and whether it is
/// `audited`, for the check reads the records in the mirror.
pub fn never(format: StorePrecision, audited: bool) -> Option<Fallback> {
    if format.packed() {
        Some(Fallback::Format)
    } else {
        audited.then_some(Fallback::Audit)
    }
}

/// Whether the products read records as this packs them.
pub fn fits(products: &Products) -> bool {
    matches!(products, Products::Packed(v) | Products::Peaks(v) if *v == DENSE_WHX)
}

/// Units and push constants of a run. The limit is that of the run: the first and the last group
/// of 16 are shared with the runs beside it only if they are counted from the start of the run.
fn launch(run: &Run) -> (u32, [u32; PC_WORDS]) {
    let mut pc = [0u32; PC_WORDS];
    pc[5] = run.first;
    pc[6] = run.word;
    pc[7] = run.rows;
    (run.rows.div_ceil(UNIT_ROWS), pc)
}

/// Identifier and GLSL of the kernel. Unit = 16 records of a run; x = 128 of their channels.
/// Push constants: p5 position of the first record, p6 its word in binding 3, p7 records.
/// It depends on the width of a record only, not on the context.
pub fn source(words: u32) -> Result<(String, String)> {
    if words == 0 || !words.is_multiple_of(128) {
        return Err(Error::Plan(format!("packed records of {words} words")));
    }
    let id = format!("pf16/attn-pack-run/kv{words}");
    let mut g = header(LANES, true, &id);
    def(&mut g, "KVW", words);
    g.push_str(F2H);
    g.push_str(
        r#"
layout(std430, set = 0, binding = 3) readonly buffer B3 { float m[]; } MR;
layout(std430, set = 0, binding = 4) writeonly buffer B4 { uint w[]; } WH;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = (FIRST + gl_WorkGroupID.y + pc.p[15]) * 16u + lane / 16u;
    uint col = gl_WorkGroupID.x * 128u + (lane % 16u) * 8u;
    if (row >= pc.p[7] || col >= KVW) return;
    uint from = pc.p[6] + row * KVW + col;
    uint to = (pc.p[5] + row) * KVW + col;
    for (uint i = 0u; i < 8u; i += 2u)
        WH.w[(to + i) / 2u] = f2h(MR.m[from + i]) | (f2h(MR.m[from + i + 1u]) << 16u);
}
"#,
    );
    Ok((id, g))
}

/// The dispatches that pack `pages` and then `new`, the rows that are in the mirror. They write
/// other records each, so only the first one waits.
#[allow(clippy::too_many_arguments)]
pub fn pieces(
    pipeline: PipelineId,
    words: u32,
    pages: &[Run],
    new: Run,
    packed: BufferId,
    unused: BufferId,
    cost: &PfCost,
    label: &str,
) -> Vec<Piece> {
    let kinds = std::iter::repeat_n(PAGES, pages.len()).chain([NEW]);
    let runs = pages.iter().chain([&new]).zip(kinds);
    let runs = runs.enumerate().map(|(i, (run, kind))| {
        let (units, pc) = launch(run);
        let mut buffers = [unused; BINDINGS - 1];
        (buffers[2], buffers[3]) = (run.buffer, packed);
        // Four bytes read and two written per value.
        let seconds = cost.bytes(f64::from(words) * f64::from(UNIT_ROWS) * 6.0);
        let name = format!("{label}{kind}");
        let stage = work(
            name,
            pipeline,
            buffers,
            pc,
            words / 128,
            units,
            seconds,
            i == 0,
        );
        Piece {
            cut: Cut::Units,
            ..Piece::plain(stage, Live::Fixed(units))
        }
    });
    runs.collect()
}

/// Puts `with` in the place of the dispatch that packs the whole context from the mirror.
pub fn replace(pieces: &mut Vec<Piece>, with: Vec<Piece>) -> Result<()> {
    let whole = |p: &Piece| matches!(&p.stage, Stage::Work(w) if w.label.ends_with(" pack-kv"));
    let mut found = (0..pieces.len()).filter(|i| whole(&pieces[*i]));
    let (Some(at), None) = (found.next(), found.next()) else {
        return Err(Error::Plan("direct_kv: not one packing step".into()));
    };
    drop(found);
    pieces.splice(at..=at, with);
    Ok(())
}

/// Counts what the pieces of a chunk do. `mirror`: the buffer, and the byte its keys and values
/// begin at.
pub fn count<'a>(
    pieces: impl Iterator<Item = &'a Piece>,
    mirror: (BufferId, u64),
    words: u32,
    fallback: Option<Fallback>,
) -> Done {
    let mut done = Done {
        fallback,
        ..Done::default()
    };
    for p in pieces {
        match &p.stage {
            Stage::Work(w) if w.label.ends_with(PAGES) => {
                done.runs += 1;
                done.rows += u64::from(w.pc[7]);
            }
            Stage::Work(w) if w.label.ends_with(NEW) => done.mirror_rows += u64::from(w.pc[7]),
            // Pages of another format: the bytes the values have in the mirror.
            Stage::Work(w) if w.label.ends_with(" records") && w.pc[2] == 1 => {
                let bytes = u64::from(w.pc[7]) * u64::from(words) * 4;
                if w.label == "load records" {
                    done.copied_bytes += bytes;
                } else {
                    done.saved_bytes += bytes;
                }
            }
            Stage::Copy {
                dst,
                dst_offset,
                bytes,
                ..
            } if *dst == mirror.0 && *dst_offset >= mirror.1 => done.copied_bytes += bytes,
            Stage::Copy {
                src,
                src_offset,
                bytes,
                ..
            } if *src == mirror.0 && *src_offset >= mirror.1 => done.saved_bytes += bytes,
            _ => {}
        }
    }
    done
}

#[cfg(test)]
mod tests {
    use super::super::{Part, UnionBufs, UnionIo, UnionKey, UnionPipes, f2h};
    use super::*;
    use crate::device::{Cmd, GridSrc};
    use crate::hazard::{Access, Checker};
    use crate::prefill::plan::{Group, plan};
    use moe_twin::attn::AttnShape;

    const KVW: u32 = 512;
    const PAGE: u64 = 256;
    const PAGES_AT: BufferId = BufferId(1);
    const MIRROR: BufferId = BufferId(2);
    const PACKED: BufferId = BufferId(3);
    const OTHER: BufferId = BufferId(4);
    const PACK: PipelineId = PipelineId(9);

    /// The records a lane reads and writes, as the text of the kernel.
    fn place(pc: &[u32; PC_WORDS], unit: u32, lane: u32) -> Option<(u32, u32)> {
        let row = (unit + pc[PC_WORDS - 1]) * UNIT_ROWS + lane / 16;
        (row < pc[7]).then(|| (pc[6] + row * KVW, pc[5] + row))
    }

    fn run(buffer: BufferId, word: u32, first: u32, rows: u32) -> Run {
        Run {
            buffer,
            word,
            first,
            rows,
        }
    }

    fn page(first: u64, count: u64, word: u64) -> PageRun {
        PageRun {
            first,
            count,
            kv: (PAGES_AT, word),
            idx: (OTHER, 0),
        }
    }

    fn all(pages: &[Run], new: Run) -> Vec<Piece> {
        let cost = PfCost::default();
        pieces(PACK, KVW, pages, new, PACKED, OTHER, &cost, "layers.3")
    }

    /// The reads and writes of the pieces after the planner cut them at `budget`: source buffer,
    /// source word and position of every record.
    fn trace(pieces: Vec<Piece>, budget: f64) -> (Vec<(BufferId, u32, u32)>, usize) {
        let label = "attention".into();
        let planned = plan(&[Group { label, pieces }], 1, budget, 1e-6).unwrap();
        let mut out = Vec::new();
        let mut starts = 0;
        for (stage, live) in planned.iter().flat_map(|p| p.stages.iter().zip(&p.live)) {
            let Stage::Work(w) = stage else {
                panic!("not a dispatch")
            };
            starts += 1;
            assert_eq!((w.x_groups, w.buffers[3]), (KVW / 128, PACKED));
            for unit in 0..*live {
                for lane in (0..LANES).step_by(16) {
                    if let Some((from, to)) = place(&w.pc, unit, lane) {
                        out.push((w.buffers[2], from, to));
                    }
                }
            }
        }
        (out, starts)
    }

    /// Every position once, from its own record: runs of any length side by side, and cut by the
    /// planner anywhere.
    #[test]
    fn every_position_is_packed_once_from_its_own_record() {
        let mut most = 0;
        for base in [1u32, 15, 16, 17, 255, 256, 300, 777] {
            for new in [1u32, 13, 16, 40] {
                for cut in [1, 7, 16, 250, 1000] {
                    for budget in [1.0, 2e-5] {
                        // Two stretches that lie far apart, and in the wrong order.
                        let cut = cut.min(base);
                        let mut pages = vec![run(PAGES_AT, 900_000, 0, cut)];
                        if base > cut {
                            pages.push(run(PAGES_AT, 7, cut, base - cut));
                        }
                        let mirror = run(MIRROR, 9_000 + base * KVW, base, new);
                        let (mut got, starts) = trace(all(&pages, mirror), budget);
                        most = most.max(starts);
                        got.sort_by_key(|g| g.2);
                        let want = |pos: u32| match pos {
                            p if p < cut => (PAGES_AT, 900_000 + p * KVW, p),
                            p if p < base => (PAGES_AT, 7 + (p - cut) * KVW, p),
                            p => (MIRROR, 9_000 + p * KVW, p),
                        };
                        let want: Vec<_> = (0..base + new).map(want).collect();
                        assert!(got == want, "{base}+{new}, cut {cut}, budget {budget}");
                    }
                }
            }
        }
        assert!(most > 10, "the planner never cut a run: {most}");
    }

    #[test]
    fn pages_side_by_side_are_one_stretch() {
        let k = u64::from(KVW);
        let size = |b: BufferId| (b == PAGES_AT).then_some(4 * 100 * PAGE * k);
        let at = |slot: u64| slot * PAGE * k;
        // Slots 3, 4 and then 1, with a last page that is not full.
        let pages = [
            page(0, PAGE, at(3)),
            page(PAGE, PAGE, at(4)),
            page(2 * PAGE, 9, at(1)),
        ];
        let base = 2 * PAGE + 9;
        let got = stretches(&pages, base, KVW, size).unwrap();
        let want = [
            run(PAGES_AT, at(3) as u32, 0, 512),
            run(PAGES_AT, at(1) as u32, 512, 9),
        ];
        assert_eq!(got, want);
        assert_eq!(stretches(&[], 0, KVW, size), Ok(vec![]));
        // The next slot of another buffer is not beside it.
        let mut other = pages;
        other[1].kv.0 = MIRROR;
        let both = |_: BufferId| size(PAGES_AT);
        assert_eq!(stretches(&other, base, KVW, both).unwrap().len(), 3);
    }

    #[test]
    fn what_does_not_fit_is_named() {
        let k = u64::from(KVW);
        let bytes = 4 * 100 * PAGE * k;
        let ask = |pages: &[PageRun], base: u64, bytes: u64| {
            stretches(pages, base, KVW, |b| (b == PAGES_AT).then_some(bytes))
        };
        let two = [page(0, PAGE, 0), page(PAGE, 5, 9 * PAGE * k)];
        assert!(ask(&two, PAGE + 5, bytes).is_ok());
        // A window, a hole, an overlap, another order, rows too few and too many.
        for (pages, base) in [
            (vec![two[1]], PAGE + 5),
            (vec![two[0], page(PAGE + 1, 4, 0)], PAGE + 5),
            (vec![two[0], page(PAGE - 1, 6, 0)], PAGE + 5),
            (vec![two[1], two[0]], PAGE + 5),
            (two.to_vec(), PAGE + 6),
            (two.to_vec(), PAGE + 4),
            (vec![], 1),
            (vec![page(0, 0, 0)], 0),
        ] {
            assert_eq!(ask(&pages, base, bytes), Err(Fallback::Gap), "{pages:?}");
        }
        // The last word of the buffer, and one word less.
        let end = 4 * (9 * PAGE + 5) * k;
        assert!(ask(&two, PAGE + 5, end).is_ok());
        assert_eq!(ask(&two, PAGE + 5, end - 4), Err(Fallback::Range));
        for word in [u64::from(u32::MAX) - 2 * k, u64::MAX - 5] {
            let far = [page(0, 5, word)];
            assert_eq!(ask(&far, 5, u64::MAX), Err(Fallback::Range));
        }
        let overflow = [page(0, 1, 0), page(1, u64::MAX, 0)];
        assert_eq!(ask(&overflow, 5, bytes), Err(Fallback::Range));
        let mut lost = two;
        lost[1].kv.0 = MIRROR;
        assert_eq!(ask(&lost, PAGE + 5, bytes), Err(Fallback::Range));
        // Every second slot.
        let apart = |n: u64| -> Vec<PageRun> {
            (0..n)
                .map(|i| page(i * PAGE, PAGE, 2 * i * PAGE * k))
                .collect()
        };
        let most = MAX_RUNS as u64;
        let room = 8 * most * PAGE * k + 4 * 4 * PAGE * k;
        assert!(ask(&apart(most), most * PAGE, room).is_ok());
        let over = ask(&apart(most + 1), (most + 1) * PAGE, room);
        assert_eq!(over, Err(Fallback::Scattered));
    }

    /// The packed records are those of the way through the mirror, for every kind of number; a
    /// page beside the right one or rows of the chunk left out are noticed.
    #[test]
    fn the_packed_bits_are_those_of_the_copies() {
        let (base, new) = (2 * PAGE as u32 + 44, 21u32);
        let slots = [5u32, 0, 3];
        let odd = [
            0x7fc0_1234,
            0x7f80_0000,
            0xff80_0000,
            0x8000_0000,
            1,
            0x3300_0000,
            0x3300_0001,
            0x387f_e000,
            0x477f_efff,
            0x477f_f000,
            0x3f80_1000,
            0x3f80_3000,
        ];
        let value = |i: u32| match i % 97 {
            n if n < odd.len() as u32 => odd[n as usize],
            _ => 0x3000_0000 + i.wrapping_mul(2_654_435_761) % 0x1800_0000,
        };
        let page_words = PAGE as u32 * KVW;
        let store: Vec<u32> = (0..7 * page_words).map(value).collect();
        let from =
            |pos: u32| slots[(pos / PAGE as u32) as usize] * page_words + pos % PAGE as u32 * KVW;
        // The mirror after the copies and the new rows.
        let record = |pos: u32| from(pos) as usize..(from(pos) + KVW) as usize;
        let mut mirror: Vec<u32> = (0..base).flat_map(|p| store[record(p)].to_vec()).collect();
        mirror.extend((0..new * KVW).map(|i| value(i + 11)));
        let half = |w: u32| f2h(f32::from_bits(w));
        let want: Vec<u16> = mirror.iter().map(|w| half(*w)).collect();
        // Without the copies nothing of the old rows is there.
        let mut bare = mirror;
        bare[..(base * KVW) as usize].fill(0x4242_4242);
        let pack = |pieces: Vec<Piece>| -> usize {
            let mut out = vec![0xdeadu16; want.len()];
            for (buffer, word, pos) in trace(pieces, 2e-5).0 {
                let data = if buffer == MIRROR { &bare } else { &store };
                for c in 0..KVW {
                    out[(pos * KVW + c) as usize] = half(data[(word + c) as usize]);
                }
            }
            out.iter().zip(&want).filter(|(a, b)| a != b).count()
        };
        let pages: Vec<PageRun> = [(0, PAGE), (PAGE, PAGE), (2 * PAGE, 44)]
            .map(|(first, count)| page(first, count, u64::from(from(first as u32))))
            .to_vec();
        let size = |_: BufferId| Some(store.len() as u64 * 4);
        let runs = stretches(&pages, u64::from(base), KVW, size).unwrap();
        let rows = run(MIRROR, base * KVW, base, new);
        assert_eq!(pack(all(&runs, rows)), 0);
        let mut beside = runs.clone();
        beside[1].word += page_words;
        assert!(pack(all(&beside, rows)) > 100_000);
        let mut short = all(&runs, rows);
        short.pop();
        assert!(pack(short) >= (new * KVW) as usize - 200);
    }

    /// One layer of a chunk that goes on after 2,000 positions, as commands: the keys of the
    /// indexer into the mirror, the rows of the chunk, the attention, the rows into their pages.
    fn layer(runs: &[Run], new: Run) -> Vec<Cmd> {
        let key = UnionKey {
            pad: Products::Peaks(DENSE_WHX).pad(),
            shape: AttnShape::NANO,
            tile: 4,
            batch: 256,
            context: 8192,
        };
        let id = PipelineId;
        let pipes = UnionPipes {
            union: id(1),
            gather: id(2),
            qk: id(3),
            soft: id(4),
            wv: id(5),
            norm: id(6),
            tm: 64,
            tn: 64,
            products: Products::Peaks(DENSE_WHX),
        };
        let bufs = UnionBufs {
            tab: BufferId(20),
            wh: PACKED,
            xh: BufferId(21),
            lg: BufferId(22),
        };
        let io = UnionIo {
            awb: BufferId(23),
            mirror: MIRROR,
            params: OTHER,
            qkv: 0,
            sel: 0,
            mixed: 0,
            kv_off: 8192 * 128,
        };
        let cost = PfCost::default();
        let args = (new.first, 0, new.rows);
        let mut pieces = super::super::pieces(
            &key,
            &pipes,
            &bufs,
            &io,
            args.0,
            args.1,
            args.2,
            &cost,
            "layers.3",
            Part::All,
        )
        .unwrap();
        replace(&mut pieces, all(runs, new)).unwrap();
        assert!(replace(&mut pieces, all(runs, new)).is_err());
        let mut keys = [OTHER; BINDINGS];
        (keys[2], keys[3]) = (BufferId(23), MIRROR);
        let dispatch = |pipeline, buffers, pc| Cmd::Dispatch {
            pipeline,
            buffers,
            grid: GridSrc::Fixed([1, 1, 1]),
            pc,
        };
        let mut out = vec![dispatch(id(7), keys, [0; PC_WORDS])];
        for p in &pieces {
            let Stage::Work(w) = &p.stage else {
                panic!("not a dispatch")
            };
            if w.barrier_before {
                out.push(Cmd::Barrier);
            }
            let mut buffers = [OTHER; BINDINGS];
            buffers[1..].copy_from_slice(&w.buffers);
            out.push(dispatch(w.pipeline, buffers, w.pc));
        }
        out.push(Cmd::Barrier);
        out.push(Cmd::Copy {
            src: MIRROR,
            src_offset: u64::from(new.word) * 4,
            dst: PAGES_AT,
            dst_offset: 0,
            bytes: u64::from(new.rows * KVW) * 4,
        });
        out
    }

    /// Hazards, overwrites and unknown pairs of the commands.
    fn check(cmds: &[Cmd]) -> [usize; 3] {
        // Bindings read and written by the kernels of `layer`.
        let table: [(u32, &[usize], &[usize]); 8] = [
            (1, &[2], &[1]),
            (3, &[1, 2, 5], &[3, 4]),
            (4, &[1, 3, 5], &[1, 5]),
            (5, &[1, 2, 5], &[3]),
            (6, &[1, 3], &[2]),
            (7, &[2], &[3]),
            (9, &[3], &[4]),
            (2, &[3], &[4]),
        ];
        let access = |p: PipelineId| {
            let (_, read, write) = table.iter().find(|t| t.0 == p.0).unwrap();
            let mut out = [Access::default(); BINDINGS];
            for b in *read {
                out[*b].read = true;
            }
            for b in *write {
                out[*b].write = true;
            }
            out
        };
        let id = source(KVW).unwrap().0;
        let name = |p: PipelineId| {
            if p == PACK {
                id.clone()
            } else {
                format!("other/{}", p.0)
            }
        };
        let mut c = Checker::new(false);
        for (i, cmd) in cmds.iter().enumerate() {
            c.command(0, i, cmd, &access, &name);
        }
        [c.found.len(), c.overwrites.len(), c.unknown.len()]
    }

    #[test]
    fn the_barriers_around_the_runs_are_needed_and_enough() {
        let runs = [run(PAGES_AT, 512_000, 0, 1003), run(PAGES_AT, 0, 1003, 997)];
        let new = run(MIRROR, 8192 * 128 + 2000 * KVW, 2000, 40);
        let cmds = layer(&runs, new);
        assert_eq!(check(&cmds), [0; 3]);
        // They wait as the whole packing step did, and not for each other.
        let is_pack = |c: &Cmd| matches!(c, Cmd::Dispatch { pipeline, .. } if *pipeline == PACK);
        let first = cmds.iter().position(is_pack).unwrap();
        assert!(matches!(cmds[first - 1], Cmd::Barrier));
        assert!(cmds[first..first + 3].iter().all(is_pack) && !is_pack(&cmds[first + 3]));
        // The products read what the runs pack, and the runs read what the rows of the chunk
        // wrote; without a wait in between both are found.
        let mut early = cmds.clone();
        assert!(matches!(early.remove(first + 3), Cmd::Barrier));
        assert!(check(&early)[0] > 0);
        let mut early: Vec<Cmd> = cmds[..first].to_vec();
        early.retain(|c| !matches!(c, Cmd::Barrier));
        early.extend_from_slice(&cmds[first..]);
        assert!(check(&early)[0] > 0);
        // Runs that share a record.
        let shared = [runs[0], run(PAGES_AT, 0, 1002, 998)];
        assert!(check(&layer(&shared, new))[1] > 0);
    }

    /// What is reported is counted from the commands: a copy that is still there shows.
    #[test]
    fn the_report_counts_commands() {
        let runs = [run(PAGES_AT, 512_000, 0, 1003), run(PAGES_AT, 0, 1003, 997)];
        let new = run(MIRROR, 2000 * KVW, 2000, 40);
        let copy = |dst, dst_offset| {
            Piece::plain(
                Stage::Copy {
                    src: PAGES_AT,
                    src_offset: 0,
                    dst,
                    dst_offset,
                    bytes: 4096,
                },
                Live::Fixed(0),
            )
        };
        let mut pieces = all(&runs, new);
        // Keys of the indexer, and rows on their way back.
        pieces.extend([copy(MIRROR, 996), copy(PAGES_AT, 5000)]);
        let got = |p: &[Piece]| count(p.iter(), (MIRROR, 1000), KVW, None);
        let want = Done {
            runs: 2,
            rows: 2000,
            mirror_rows: 40,
            ..Done::default()
        };
        assert_eq!(got(&pieces), want);
        pieces.push(copy(MIRROR, 1000));
        assert_eq!(got(&pieces).copied_bytes, 4096);
        assert_eq!(got(&pieces).to_json()["kv_bytes_copied"], 4096);
        let Stage::Copy {
            mut dst_offset,
            bytes,
            ..
        } = copy(PAGES_AT, 0).stage
        else {
            panic!("a copy")
        };
        for (src_offset, saved) in [(996, 0), (1000, bytes)] {
            dst_offset += bytes;
            let back = Stage::Copy {
                src: MIRROR,
                src_offset,
                dst: PAGES_AT,
                dst_offset,
                bytes,
            };
            pieces.push(Piece::plain(back, Live::Fixed(0)));
            assert_eq!(got(&pieces).saved_bytes, saved);
        }
    }

    #[test]
    fn a_check_and_other_formats_keep_the_copies() {
        assert_eq!(never(StorePrecision::F32, false), None);
        assert_eq!(never(StorePrecision::F32, true), Some(Fallback::Audit));
        for format in [StorePrecision::F16, StorePrecision::Fp8] {
            assert_eq!(never(format, false), Some(Fallback::Format));
        }
        let fits = |text: &str| fits(&super::super::UnionOptions::parse(text).unwrap().products);
        assert!(fits("4,256,p64") && fits("4,256,p64m"));
        for other in ["p128", "g64", "64", "128", "twin", "gtwin"] {
            assert!(!fits(&format!("4,256,{other}")), "{other}");
        }
    }

    #[test]
    fn the_kernel_has_a_name_of_its_own_and_translates() {
        let key = UnionKey {
            pad: 0,
            shape: AttnShape::NANO,
            tile: 4,
            batch: 256,
            context: 8192,
        };
        let (id, text) = source(KVW).unwrap();
        let (old, before) = super::super::packed::pack(&key).unwrap();
        assert_ne!(id, old);
        // The same function rounds in both.
        assert!(text.contains(F2H) && before.contains(F2H));
        assert!(source(0).is_err() && source(500).is_err());
        let Some(mut k) = crate::kernels::for_test("direct_kv") else {
            return;
        };
        let access = crate::hazard::spirv_access(&k.compiler.spirv(&text).unwrap());
        for (binding, a) in access.iter().enumerate().skip(1) {
            assert_eq!((a.read, a.write), (binding == 3, binding == 4), "{binding}");
        }
    }
}
