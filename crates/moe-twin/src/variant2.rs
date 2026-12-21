//! Expert records in other layouts, and the twins of the orders of
//! summation the second round of kernel variants uses.
//!
//! A layout only moves words: every layout of an expert record has the size
//! of the standard record ([`ExpertWeights::record`]), the up part keeps the
//! first `hidden * w1_row_words` words and the down part the rest. The index
//! functions here are the single definition of where a word goes; the
//! kernels compute the same indices.
//!
//! Up part:
//!
//! * [`UpLayout::Std`]: one row record after the other (codes, then the
//!   scale words of the row).
//! * [`UpLayout::T64`]: tiles of 64 rows; inside a tile, chunks of four
//!   blocks (128 inputs); inside a chunk, block by block the four code words
//!   of all 64 rows (`[block][row][word]`), then one scale word per row. A
//!   wave with one lane per row reads 1 KiB in one piece per block.
//! * [`UpLayout::C32`]: groups of 32 rows, chunk by chunk; per chunk two
//!   instruction slices `[i][lane][word]` with lane `l` holding row `l / 2`
//!   and block `2 (l mod 2) + i` of the chunk, then one scale word per row. A
//!   wave of two lanes per row reads 2 KiB per chunk in two pieces.
//!
//! Down part:
//!
//! * [`DownLayout::Std`]: column-major codes of all columns, then the scales
//!   of every block of 32 columns.
//! * [`DownLayout::Grouped`]: block by block (32 columns): the scales of the
//!   block, then the codes in groups of `dg` columns, `[group][word][column
//!   in group]`, so that one lane reads the word of its eight outputs for
//!   `dg` columns in one load.

use crate::expert::{ExpertShape, ExpertWeights, act};
use crate::numeric::{e2m1, e8m0};
use crate::variant::{ExpertOrder, expert_down, expert_hidden};

/// Layout of the up part of a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UpLayout {
    /// Row records.
    Std,
    /// Tiles of 64 rows, block-major per chunk.
    T64,
    /// Groups of 32 rows, two lanes per row and chunk.
    C32,
}

/// Layout of the down part of a record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DownLayout {
    /// Column-major codes, scales after all codes.
    Std,
    /// Per block of 32 columns: scales, then codes in groups of `dg` columns.
    Grouped(u32),
}

/// Layout of an expert record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    /// Up part.
    pub up: UpLayout,
    /// Down part.
    pub down: DownLayout,
}

/// Rows of a [`UpLayout::T64`] tile.
pub const TILE: u32 = 64;
/// Rows of a [`UpLayout::C32`] group.
pub const GROUP: u32 = 32;
/// Blocks of a chunk.
pub const CHUNK_BLOCKS: u32 = 4;

impl Layout {
    /// The standard record.
    pub const STD: Layout = Layout {
        up: UpLayout::Std,
        down: DownLayout::Std,
    };

    /// Short name (part of kernel identifiers).
    pub fn name(&self) -> String {
        let up = match self.up {
            UpLayout::Std => "ustd",
            UpLayout::T64 => "t64",
            UpLayout::C32 => "c32",
        };
        match self.down {
            DownLayout::Std => format!("{up}-dstd"),
            DownLayout::Grouped(g) => format!("{up}-dg{g}"),
        }
    }

    /// Whether the layout fits the shape.
    pub fn check(&self, s: ExpertShape) -> Result<(), String> {
        let nblk = s.latent / 32;
        match self.up {
            UpLayout::Std => {}
            UpLayout::T64 => {
                if !s.hidden.is_multiple_of(TILE) {
                    return Err(format!("t64 needs hidden % 64 == 0, not {}", s.hidden));
                }
            }
            UpLayout::C32 => {
                if !s.hidden.is_multiple_of(GROUP) || !nblk.is_multiple_of(CHUNK_BLOCKS) {
                    return Err("c32 needs hidden % 32 == 0 and latent % 128 == 0".into());
                }
            }
        }
        if let DownLayout::Grouped(g) = self.down
            && !matches!(g, 1 | 2 | 4 | 8)
        {
            return Err(format!("column groups of {g}: 1, 2, 4 or 8"));
        }
        if !s.record_words().is_multiple_of(4) {
            return Err("record size must be a multiple of 16 bytes for vector loads".into());
        }
        Ok(())
    }
}

/// Chunks per row (`ceil(nblk / 4)`), equal to the scale words per row.
pub fn chunks(s: ExpertShape) -> u32 {
    (s.latent / 32).div_ceil(CHUNK_BLOCKS)
}

/// Words of a full T64 chunk: four blocks of 64 rows plus 64 scale words.
pub fn t64_chunk_words() -> u32 {
    TILE * (4 * CHUNK_BLOCKS + 1)
}

/// Words of one T64 tile.
pub fn t64_tile_words(s: ExpertShape) -> u32 {
    TILE * s.w1_row_words()
}

/// T64: word `w` (0..4) of block `b` of row `r`.
pub fn t64_code(s: ExpertShape, r: u32, b: u32, w: u32) -> u32 {
    let (t, lane) = (r / TILE, r % TILE);
    let (m, kk) = (b / CHUNK_BLOCKS, b % CHUNK_BLOCKS);
    t * t64_tile_words(s) + m * t64_chunk_words() + (kk * TILE + lane) * 4 + w
}

/// T64: scale word `m` (blocks `4m .. 4m + 3`) of row `r`.
pub fn t64_scale(s: ExpertShape, r: u32, m: u32) -> u32 {
    let (t, lane) = (r / TILE, r % TILE);
    let nb = (s.latent / 32 - m * CHUNK_BLOCKS).min(CHUNK_BLOCKS);
    t * t64_tile_words(s) + m * t64_chunk_words() + nb * TILE * 4 + lane
}

/// Words of one C32 chunk of a row group (2 x 64 lanes x 4 words + 32
/// scale words).
pub fn c32_chunk_words() -> u32 {
    GROUP * (4 * CHUNK_BLOCKS + 1)
}

/// C32: word `w` of block `b` of row `r`.
pub fn c32_code(s: ExpertShape, r: u32, b: u32, w: u32) -> u32 {
    let (g, rr) = (r / GROUP, r % GROUP);
    let (m, kk) = (b / CHUNK_BLOCKS, b % CHUNK_BLOCKS);
    let (half, i) = (kk / 2, kk % 2);
    let lane = 2 * rr + half;
    g * GROUP * s.w1_row_words() + m * c32_chunk_words() + (i * 64 + lane) * 4 + w
}

/// C32: scale word `m` of row `r`.
pub fn c32_scale(s: ExpertShape, r: u32, m: u32) -> u32 {
    let (g, rr) = (r / GROUP, r % GROUP);
    g * GROUP * s.w1_row_words() + m * c32_chunk_words() + 2 * 64 * 4 + rr
}

/// Words of one block of 32 columns in the grouped down layout.
pub fn grouped_block_words(s: ExpertShape) -> u32 {
    s.w2_scale_block_words() + 32 * s.w2_col_words()
}

/// Grouped down layout: word `j` of column `c` (record offset).
pub fn grouped_code(s: ExpertShape, dg: u32, c: u32, j: u32) -> u32 {
    let (cb, ci) = (c / 32, c % 32);
    let cw = s.w2_col_words();
    s.w2_code_offset()
        + cb * grouped_block_words(s)
        + s.w2_scale_block_words()
        + (ci / dg) * cw * dg
        + j * dg
        + ci % dg
}

/// Grouped down layout: scale word `i` of column block `cb`.
pub fn grouped_scale(s: ExpertShape, cb: u32, i: u32) -> u32 {
    s.w2_code_offset() + cb * grouped_block_words(s) + i
}

/// The record of `ex` in `layout`.
pub fn repack(ex: &ExpertWeights, layout: Layout) -> Vec<u32> {
    let std = ex.record();
    let s = ex.shape;
    let mut out = std.clone();
    let rw = s.w1_row_words();
    let nblk = s.latent / 32;
    let cw = s.latent / 8;
    match layout.up {
        UpLayout::Std => {}
        UpLayout::T64 | UpLayout::C32 => {
            for r in 0..s.hidden {
                for b in 0..nblk {
                    for w in 0..4 {
                        let src = std[(r * rw + b * 4 + w) as usize];
                        let at = if layout.up == UpLayout::T64 {
                            t64_code(s, r, b, w)
                        } else {
                            c32_code(s, r, b, w)
                        };
                        out[at as usize] = src;
                    }
                }
                for m in 0..chunks(s) {
                    let src = std[(r * rw + cw + m) as usize];
                    let at = if layout.up == UpLayout::T64 {
                        t64_scale(s, r, m)
                    } else {
                        c32_scale(s, r, m)
                    };
                    out[at as usize] = src;
                }
            }
        }
    }
    if let DownLayout::Grouped(dg) = layout.down {
        let (co, so) = (s.w2_code_offset(), s.w2_scale_offset());
        let colw = s.w2_col_words();
        let sb = s.w2_scale_block_words();
        for c in 0..s.hidden {
            for j in 0..colw {
                out[grouped_code(s, dg, c, j) as usize] = std[(co + c * colw + j) as usize];
            }
        }
        for cb in 0..s.hidden / 32 {
            for i in 0..sb {
                out[grouped_scale(s, cb, i) as usize] = std[(so + cb * sb + i) as usize];
            }
        }
    }
    out
}

/// Order of summation of an up-projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UpOrder {
    /// `n` lanes per row over interleaved blocks, tree over the lanes (see
    /// [`ExpertOrder::up_lanes`]; 1 is the standard order).
    Lanes(u32),
    /// Per chunk of four blocks `lanes` lanes, each over its contiguous
    /// blocks in ascending order, the tree over the lanes; the chunk sums of
    /// a row are added in ascending order starting from `+0`.
    Chunked {
        /// Lanes per row and chunk (1, 2 or 4).
        lanes: u32,
    },
}

/// Order of summation of a block variant of the second round.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Order2 {
    /// Up-projection.
    pub up: UpOrder,
    /// Columns per slice of the down-projection.
    pub down_slice: u32,
}

impl Order2 {
    /// The standard order for `hidden` units.
    pub fn standard(hidden: u32) -> Order2 {
        Order2 {
            up: UpOrder::Lanes(1),
            down_slice: hidden,
        }
    }

    /// Name of the generation (empty for the standard order).
    pub fn generation(&self, hidden: u32) -> String {
        let mut parts = Vec::new();
        match self.up {
            UpOrder::Lanes(1) => {}
            UpOrder::Lanes(n) => parts.push(format!("G-up{n}")),
            UpOrder::Chunked { lanes } => parts.push(format!("G-chunk128x{lanes}")),
        }
        if self.down_slice != hidden {
            parts.push(format!("G-slice-{}", self.down_slice));
        }
        parts.join("+")
    }

    fn old(&self) -> ExpertOrder {
        ExpertOrder {
            up_lanes: match self.up {
                UpOrder::Lanes(n) => n,
                UpOrder::Chunked { .. } => 1,
            },
            down_slice: self.down_slice,
            up_int8: false,
        }
    }
}

/// `sc * ((t0 + t1) + (t2 + t3))` of block `b` of row `r`, the block sum of
/// the standard row product.
fn block_term(
    ex: &ExpertWeights,
    value: &[f32],
    scale: &[f32],
    xn: &[f32],
    r: usize,
    b: usize,
) -> f32 {
    let l = ex.shape.latent as usize;
    let nblk = l / 32;
    let sc = scale[ex.w1_scales[r * nblk + b] as usize];
    let mut t = [0f32; 4];
    for j in 0..8 {
        for (i, ti) in t.iter_mut().enumerate() {
            let c = b * 32 + j * 4 + i;
            *ti += value[ex.w1_codes[r * l + c] as usize] * xn[c];
        }
    }
    sc * ((t[0] + t[1]) + (t[2] + t[3]))
}

/// Intermediate values (after the activation) of one expert for one row in
/// the up order `up`.
pub fn hidden2(ex: &ExpertWeights, xn: &[f32], up: UpOrder) -> Vec<f32> {
    match up {
        UpOrder::Lanes(n) => expert_hidden(
            ex,
            xn,
            ExpertOrder {
                up_lanes: n,
                down_slice: ex.shape.hidden,
                up_int8: false,
            },
        ),
        UpOrder::Chunked { lanes } => {
            let value: Vec<f32> = (0..16).map(e2m1).collect();
            let scale: Vec<f32> = (0..=255u8).map(e8m0).collect();
            let nblk = ex.shape.latent as usize / 32;
            let lanes = lanes.clamp(1, CHUNK_BLOCKS) as usize;
            let per = CHUNK_BLOCKS as usize / lanes;
            (0..ex.shape.hidden as usize)
                .map(|r| {
                    let mut z = 0f32;
                    for m in 0..nblk.div_ceil(4) {
                        let mut slots = vec![0f32; lanes];
                        for (q, slot) in slots.iter_mut().enumerate() {
                            let mut acc = 0f32;
                            for i in 0..per {
                                let b = 4 * m + q * per + i;
                                if b < nblk {
                                    acc += block_term(ex, &value, &scale, xn, r, b);
                                }
                            }
                            *slot = acc;
                        }
                        let mut s = lanes / 2;
                        while s > 0 {
                            for li in 0..s {
                                slots[li] += slots[li + s];
                            }
                            s /= 2;
                        }
                        z += slots[0];
                    }
                    act(z)
                })
                .collect()
        }
    }
}

/// The expert block in `order`: `live * latent` outputs, and the share of
/// zero intermediate values.
pub fn block2(
    experts: &[ExpertWeights],
    x: &[f32],
    sel: &[u32],
    weights: &[f32],
    live: usize,
    order: Order2,
) -> Vec<f32> {
    let shape = experts[0].shape;
    let (l, k) = (shape.latent as usize, shape.top_k as usize);
    let mut y = vec![0f32; live * l];
    for n in 0..live {
        let xn = &x[n * l..(n + 1) * l];
        for ki in 0..k {
            let ex = &experts[sel[n * k + ki] as usize];
            let h = hidden2(ex, xn, order.up);
            let z = expert_down(ex, &h, order.old());
            for o in 0..l {
                y[n * l + o] += weights[n * k + ki] * z[o];
            }
        }
    }
    y
}

/// Down-projection of one expert in `order` (for callers that compute the
/// intermediate values in parallel).
pub fn down2(ex: &ExpertWeights, h: &[f32], order: Order2) -> Vec<f32> {
    expert_down(ex, h, order.old())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expert::block_reference;
    use crate::mathfn::same_bits;

    fn experts(shape: ExpertShape, count: usize, seed: u32) -> Vec<ExpertWeights> {
        let (l, h) = (shape.latent as usize, shape.hidden as usize);
        let mut s = seed;
        let mut next = move || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 16) as u8
        };
        (0..count)
            .map(|_| ExpertWeights {
                shape,
                w1_codes: (0..h * l).map(|_| next() & 15).collect(),
                w1_scales: (0..h * l / 32).map(|_| 118 + next() % 6).collect(),
                w2_codes: (0..h * l).map(|_| next() & 15).collect(),
                w2_scales: (0..h * l / 32).map(|_| 118 + next() % 6).collect(),
            })
            .collect()
    }

    const SHAPES: [ExpertShape; 3] = [
        ExpertShape {
            latent: 128,
            hidden: 128,
            top_k: 2,
        },
        ExpertShape {
            latent: 96,
            hidden: 192,
            top_k: 2,
        },
        ExpertShape {
            latent: 256,
            hidden: 64,
            top_k: 2,
        },
    ];

    #[test]
    fn every_layout_is_a_permutation_of_the_record() {
        for s in SHAPES {
            let ex = &experts(s, 1, 3)[0];
            let mut std = ex.record();
            std.sort_unstable();
            for up in [UpLayout::Std, UpLayout::T64, UpLayout::C32] {
                for down in [
                    DownLayout::Std,
                    DownLayout::Grouped(1),
                    DownLayout::Grouped(2),
                    DownLayout::Grouped(4),
                    DownLayout::Grouped(8),
                ] {
                    let lay = Layout { up, down };
                    if lay.check(s).is_err() {
                        continue;
                    }
                    // Index maps are injective and stay in their part.
                    let mut seen = vec![false; s.record_words() as usize];
                    let up_end = s.w2_code_offset();
                    for r in 0..s.hidden {
                        for b in 0..s.latent / 32 {
                            for w in 0..4 {
                                let at = match up {
                                    UpLayout::Std => r * s.w1_row_words() + b * 4 + w,
                                    UpLayout::T64 => t64_code(s, r, b, w),
                                    UpLayout::C32 => c32_code(s, r, b, w),
                                };
                                assert!(at < up_end && !seen[at as usize]);
                                seen[at as usize] = true;
                            }
                        }
                    }
                    let mut packed = repack(ex, lay);
                    assert_eq!(packed.len(), s.record_words() as usize);
                    packed.sort_unstable();
                    assert_eq!(packed, std, "{}", lay.name());
                }
            }
        }
    }

    #[test]
    fn orders_match_the_standard_twin_where_they_claim_to() {
        let s = SHAPES[0];
        let ex = experts(s, 3, 9);
        let x: Vec<f32> = (0..2 * 128)
            .map(|i| ((i * 31 % 89) as f32 - 44.0) / 30.0)
            .collect();
        let sel = vec![0, 1, 2, 0];
        let w = vec![0.3, 0.2, 0.25, 0.1];
        let want = block_reference(&ex, &x, &sel, &w, 2);
        let std = block2(&ex, &x, &sel, &w, 2, Order2::standard(128));
        assert!(std.iter().zip(&want.y).all(|(a, b)| same_bits(*a, *b)));
        for up in [
            UpOrder::Lanes(4),
            UpOrder::Chunked { lanes: 2 },
            UpOrder::Chunked { lanes: 1 },
        ] {
            let o = Order2 { up, down_slice: 32 };
            let got = block2(&ex, &x, &sel, &w, 2, o);
            for ((a, b), t) in got.iter().zip(&want.y).zip(&want.tol) {
                assert!((f64::from(*a) - f64::from(*b)).abs() <= *t);
            }
            assert!(!o.generation(128).is_empty());
        }
    }
}
