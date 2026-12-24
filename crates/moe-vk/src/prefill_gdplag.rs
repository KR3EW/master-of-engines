//! The steps of a GDP layer beside each other, a stretch of rows apart.
//!
//! The state takes the rows of a chunk one after the other and leaves most of the device idle;
//! the input product before it is the largest product of the model and only computes. Rows do
//! not need the whole product: the convolution of a stretch needs that stretch and three rows
//! before it, the state of a stretch what the state of the rows before left. So the chunk is
//! cut into stretches, and between two barriers run, for four stretches in a row, the state of
//! the first, the convolution of the second, the copy of the raw rows at its edges for the
//! third, and the product of the fourth. The kernels and what each computes for a row stay the
//! same; only the product starts at a row of its own ([`super::f16::wide::from_source`]).
use super::gdpseq::fold::FoldPlan;
use super::ops::{Cut, Live, Piece};
use crate::device::{BINDINGS, BufferId, PC_WORDS};
use crate::error::{Error, Result};
use crate::seq::Stage;
use moe_twin::trunk::GdpShape;

/// Rows of a stretch are a multiple of this: a band of token tiles of the product, whose
/// weights are read once per band anyway.
pub const BAND: u32 = 512;
/// Stretches of a chunk at most.
pub const MOST: u32 = 8;
/// Push-constant words that name the rows `[first, end)` of a step for the check of barriers.
/// The kernels of edges and convolution do not read them.
const NAMED: (usize, usize) = (10, 13);

/// The stretches of a chunk; none if it is too short for two. A small rest goes with the
/// stretch before it: beside so little no other step gets far.
pub fn stretches(rows: u32) -> Option<Vec<(u32, u32)>> {
    let step = rows.div_ceil(MOST).next_multiple_of(BAND);
    let mut cut: Vec<_> = (0..rows.div_ceil(step))
        .map(|i| (i * step, ((i + 1) * step).min(rows)))
        .collect();
    if cut.len() > 1 && rows - cut[cut.len() - 1].0 < BAND / 2 {
        cut.pop();
        cut.last_mut()?.1 = rows;
    }
    (cut.len() > 1).then_some(cut)
}

/// The part `[from, to)` of the units of a piece.
fn units(piece: &Piece, from: u32, to: u32, rows: (u32, u32)) -> Result<Piece> {
    let mut p = piece.clone();
    let Stage::Work(w) = &mut p.stage else {
        return Err(Error::Plan("GDP stretches: a step without work".into()));
    };
    w.pc[super::kern::PC_UNIT_OFFSET] += from;
    w.max_units = to - from;
    (w.pc[NAMED.0], w.pc[NAMED.1]) = rows;
    p.live = Live::Fixed(to - from);
    Ok(p)
}

/// The steps in their new order. `product` makes the input product of a stretch; `edges`,
/// `fold` and `state` are the pieces of the whole chunk.
pub fn pieces(
    rows: u32,
    cut: &[(u32, u32)],
    mut product: impl FnMut((u32, u32)) -> Result<Piece>,
    [edges, fold, state]: [&Piece; 3],
) -> Result<Vec<Piece>> {
    let block = FoldPlan::DEFAULT.block;
    let blocks = rows.div_ceil(block);
    if edges.live != Live::Fixed(blocks) || fold.live != Live::Fixed(blocks) {
        return Err(Error::Plan("GDP stretches: blocks of the chunk".into()));
    }
    let n = cut.len();
    let mut out = Vec::new();
    for k in 0..n + 3 {
        let at = |lag: usize| k.checked_sub(lag).and_then(|i| cut.get(i)).copied();
        let mut group = Vec::new();
        // The small steps first: a device starts groups in order, and the product fills
        // whatever they leave.
        if let Some((first, end)) = at(3) {
            group.push(Piece {
                cut: Cut::Span(first, end - first),
                ..state.clone()
            });
        }
        if let Some((first, end)) = at(2) {
            group.push(units(
                fold,
                first / block,
                end.div_ceil(block),
                (first, end),
            )?);
        }
        if let Some((first, end)) = at(1) {
            // The rows before a block: those of the first block of the next stretch are raw
            // now and will not be once this stretch is convolved.
            let from = if first == 0 { 0 } else { first / block + 1 };
            let to = (end.div_ceil(block) + 1).min(blocks);
            if from < to {
                group.push(units(edges, from, to, (first, end))?);
            }
        }
        if let Some(rows) = at(0) {
            group.push(product(rows)?);
        }
        for (i, p) in group.iter_mut().enumerate() {
            if let Stage::Work(w) = &mut p.stage {
                w.barrier_before = i == 0;
            }
        }
        out.extend(group);
    }
    Ok(out)
}

type Key = (
    crate::device::PipelineId,
    [BufferId; BINDINGS],
    [u32; PC_WORDS],
);

/// Place of a step in the order, its rows, its projections (base and stride).
type Touched = (u32, (u32, u32), (u32, u32));

/// What a step touches, from its push constants.
fn step(k: &Key, name: &str) -> Option<Touched> {
    let p = &k.2;
    // Other distances in workgroup memory; the buffers are used the same way.
    let name = name.strip_suffix(crate::even_rows::MARK).unwrap_or(name);
    let named = (p[NAMED.0], p[NAMED.1]);
    if name.starts_with("pf-gdp-seq/") {
        Some((0, (p[10], p[10].checked_add(p[11])?), (p[1], p[2])))
    } else if name.starts_with("pf-gdp-fold/") {
        Some((1, named, (p[1], p[2])))
    } else if name.starts_with("pf-conv-edge/") {
        Some((2, named, (p[1], p[2])))
    } else if name.ends_with("/from") {
        Some((3, (p[14], p[3]), (p[6], p[7])))
    } else {
        None
    }
}

/// Whether two steps of one layer may run at the same time: a later step works on rows behind
/// those of an earlier one, and what they write besides lies apart.
pub fn apart(a: &Key, b: &Key, names: [&str; 2]) -> bool {
    let (Some(x), Some(y)) = (step(a, names[0]), step(b, names[1])) else {
        return false;
    };
    let ((a, x), (b, y)) = if x.0 <= y.0 {
        ((a, x), (b, y))
    } else {
        ((b, y), (a, x))
    };
    // Earlier step, rows before; the same projections, whose rows are then apart.
    if x.0 == y.0 || x.1.0 >= x.1.1 || y.1.0 >= y.1.1 || x.1.1 > y.1.0 || x.2 != y.2 {
        return false;
    }
    let s = GdpShape::NANO;
    let meet = |(p, m): (u64, u64), (q, n): (u64, u64)| p < q + n && q < p + m;
    let w = |v: u32| u64::from(v);
    let rows = |base: u32, stride: u32, (f, e): (u32, u32)| {
        (w(base) + w(f) * w(stride), w(e - f) * w(stride))
    };
    let window = w(s.channels()) * w(s.taps - 1);
    let block = w(FoldPlan::DEFAULT.block);
    // Words of the work buffer a step uses besides the projections.
    let more = |k: &Key, (place, r, _): Touched| -> Vec<(u64, u64)> {
        let p = &k.2;
        match place {
            0 => vec![rows(p[6], p[7], r)],
            1 => vec![(
                w(p[8]) + w(r.0) / block * window,
                w(r.1).div_ceil(block) * window - w(r.0) / block * window,
            )],
            // Block 0 only with the first rows, else from the block after them.
            2 => {
                let from = if r.0 == 0 { 0 } else { w(r.0) / block + 1 };
                let to = w(r.1).div_ceil(block) + 1;
                vec![(w(p[8]) + from * window, (to - from) * window)]
            }
            // The input, in halves.
            _ => vec![rows(p[4] / 2, p[5] / 2, r)],
        }
    };
    let proj = |(_, r, (base, stride)): Touched| rows(base, stride, r);
    let (ma, mb) = (more(a, x), more(b, y));
    if ma
        .iter()
        .any(|m| mb.iter().any(|n| meet(*m, *n)) || meet(*m, proj(y)))
        || mb.iter().any(|m| meet(*m, proj(x)))
    {
        return false;
    }
    // In a slot of the state pool: the state, and the window the convolution leaves. The copy
    // of the edges reads the window for the first rows only, before any step wrote it.
    match (x.0, y.0) {
        (0, 1) => {
            let z = (w(a.2[5]), w(s.heads * s.value_dim * s.key_dim));
            !meet(z, (w(b.2[7]), window))
        }
        (_, 2) => y.1.0 > 0,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::PipelineId;
    use crate::seq::Work;

    /// The check for missing barriers knows the steps by the names of their kernels.
    #[test]
    fn a_kernel_with_even_rows_is_the_same_step() {
        let k: Key = (PipelineId(0), [BufferId(0); BINDINGS], [7; PC_WORDS]);
        let name = "pf16/pv-f16/x/from";
        let even = format!("{name}{}", crate::even_rows::MARK);
        assert!(step(&k, name).is_some_and(|s| s.0 == 3));
        assert_eq!(step(&k, name), step(&k, &even));
        assert_eq!(step(&k, "pf16/pv-f16/x/even"), None);
    }

    #[test]
    fn stretches_cover_the_chunk_in_whole_bands() {
        for rows in [2, 512, 533, 767] {
            assert_eq!(stretches(rows), None, "{rows}");
        }
        for rows in [768, 1024, 1058, 2105, 4096, 7765, 8192, 8386, 10240, 12288] {
            let cut = stretches(rows).unwrap();
            assert!((2..=MOST as usize).contains(&cut.len()), "{rows} {cut:?}");
            assert_eq!((cut[0].0, cut[cut.len() - 1].1), (0, rows));
            assert!(cut.windows(2).all(|w| w[0].1 == w[1].0));
            assert!(cut.iter().all(|c| c.0 % BAND == 0 && c.1 - c.0 >= BAND / 2));
        }
    }

    const PROJ: (u32, u32) = (30_000_000, 18_528);

    /// Steps are told apart by their pipeline: 0 state, 1 convolution, 2 edges, 3 product.
    fn piece(kind: u32, units: u32, set: &[(usize, u32)]) -> Piece {
        let mut pc = [0; PC_WORDS];
        for (i, v) in set {
            pc[*i] = *v;
        }
        Piece {
            cut: Cut::Units,
            ..Piece::plain(
                Stage::Work(Work {
                    label: String::new(),
                    pipeline: PipelineId(kind),
                    buffers: [BufferId(0); BINDINGS - 1],
                    pc,
                    x_groups: 1,
                    max_units: units,
                    seconds_per_unit: 1e-3,
                    weight_bytes_per_unit: 0,
                    barrier_before: true,
                    count_source: 0,
                }),
                Live::Fixed(units),
            )
        }
    }

    fn order(rows: u32) -> Vec<Piece> {
        let blocks = rows.div_ceil(64);
        let shared = [
            (1, PROJ.0),
            (2, PROJ.1),
            (8, 900_000_000),
            (11, rows),
            (7, 200_000),
        ];
        let edges = piece(2, blocks, &shared);
        let fold = piece(1, blocks, &shared);
        let state = piece(
            0,
            192,
            &[
                (1, PROJ.0),
                (2, PROJ.1),
                (6, 700_000_000),
                (7, 1536),
                (11, rows),
            ],
        );
        let product = |(first, end): (u32, u32)| {
            Ok(piece(
                3,
                145,
                &[(3, end), (14, first), (5, 3072), (6, PROJ.0), (7, PROJ.1)],
            ))
        };
        pieces(
            rows,
            &stretches(rows).unwrap(),
            product,
            [&edges, &fold, &state],
        )
        .unwrap()
    }

    /// Which step a piece of [`order`] is, and its rows.
    fn told(p: &Piece) -> (usize, (u32, u32)) {
        let Stage::Work(w) = &p.stage else { panic!() };
        let rows = match (w.pipeline.0, p.cut) {
            (0, Cut::Span(first, n)) => (first, first + n),
            (3, _) => (w.pc[14], w.pc[3]),
            _ => (w.pc[10], w.pc[13]),
        };
        (w.pipeline.0 as usize, rows)
    }

    /// Every row is worked on after all it needs, over a barrier: played through in order.
    #[test]
    fn every_step_finds_what_it_needs() {
        for rows in [1024u32, 1058, 2105, 8192, 8386, 10240] {
            let blocks = rows.div_ceil(64) as usize;
            // Per row: 0 nothing, 1 raw, 2 convolved. Per block: its edge is there.
            let (mut row, mut edge) = (vec![0u8; rows as usize], vec![false; blocks]);
            let (mut stated, mut seen) = (0u32, [0u32; 4]);
            let all = order(rows);
            let mut i = 0;
            while i < all.len() {
                let mut j = i + 1;
                let opens = |p: &Piece| matches!(&p.stage, Stage::Work(w) if w.barrier_before);
                assert!(opens(&all[i]));
                while j < all.len() && !opens(&all[j]) {
                    j += 1;
                }
                // All steps of a group see what was there at its barrier.
                let (row0, edge0) = (row.clone(), edge.clone());
                for p in &all[i..j] {
                    let (kind, (f, e)) = told(p);
                    let Stage::Work(w) = &p.stage else { panic!() };
                    seen[kind] += 1;
                    match kind {
                        3 => (f..e).for_each(|r| {
                            assert_eq!(std::mem::replace(&mut row[r as usize], 1), 0);
                        }),
                        2 => {
                            for b in w.pc[15]..w.pc[15] + w.max_units {
                                if b > 0 {
                                    let r = b as usize * 64;
                                    assert!(row0[r - 3..r].iter().all(|v| *v == 1), "{rows} {b}");
                                }
                                assert!(!std::mem::replace(&mut edge[b as usize], true));
                            }
                        }
                        1 => {
                            for b in w.pc[15]..w.pc[15] + w.max_units {
                                assert!(edge0[b as usize], "{rows}: edge of block {b}");
                                for r in b * 64..(b * 64 + 64).min(rows) {
                                    assert_eq!(row0[r as usize], 1);
                                    row[r as usize] = 2;
                                }
                            }
                        }
                        _ => {
                            assert_eq!(f, stated, "the state goes on where it stopped");
                            assert!(row0[f as usize..e as usize].iter().all(|v| *v == 2));
                            stated = e;
                        }
                    }
                }
                i = j;
            }
            assert_eq!(stated, rows);
            assert!(row.iter().all(|v| *v == 2) && edge.iter().all(|e| *e));
            assert!(seen.iter().all(|n| *n > 1), "{rows}: {seen:?}");
        }
    }

    #[test]
    fn only_steps_on_rows_apart_are_excused() {
        let names = [
            "pf-gdp-seq/x",
            "pf-gdp-fold/x",
            "pf-conv-edge/x",
            "pf16/x/from",
        ];
        let key = |kind: usize, f: u32, e: u32| -> Key {
            let mut p = [0; PC_WORDS];
            (p[1], p[2]) = PROJ;
            match kind {
                0 => {
                    (p[5], p[6], p[7]) = (0, 700_000_000, 1536);
                    (p[10], p[11]) = (f, e - f);
                }
                3 => {
                    (p[3], p[14]) = (e, f);
                    (p[4], p[5], p[6], p[7]) = (0, 3072, PROJ.0, PROJ.1);
                }
                _ => {
                    (p[7], p[8]) = (200_000, 900_000_000);
                    (p[10], p[13]) = (f, e);
                }
            }
            (PipelineId(kind as u32), [BufferId(0); BINDINGS], p)
        };
        for a in 0..4 {
            for b in a + 1..4 {
                let n = [names[a], names[b]];
                assert!(apart(&key(a, 0, 512), &key(b, 512, 1024), n), "{n:?}");
                assert!(apart(&key(b, 512, 1024), &key(a, 0, 512), [n[1], n[0]]));
                // The same rows, or the later step in front.
                assert!(!apart(&key(a, 0, 512), &key(b, 0, 512), n));
                assert!(!apart(&key(a, 0, 576), &key(b, 512, 1024), n));
                assert!(!apart(&key(a, 512, 1024), &key(b, 0, 512), n));
            }
        }
        // The read-out on the edges, the input on the projections, another layer's stride.
        let mut k = key(0, 0, 512);
        k.2[6] = 900_000_000 + 9 * 50_688;
        assert!(!apart(&k, &key(1, 512, 1024), [names[0], names[1]]));
        let mut k = key(3, 512, 1024);
        k.2[4] = 2 * PROJ.0;
        assert!(!apart(&key(1, 0, 512), &k, [names[1], names[3]]));
        let mut k = key(3, 512, 1024);
        k.2[7] += 4;
        assert!(!apart(&key(1, 0, 512), &k, [names[1], names[3]]));
        assert!(!apart(
            &key(0, 0, 512),
            &key(3, 512, 1024),
            [names[0], "pf16/x"]
        ));
    }
}
