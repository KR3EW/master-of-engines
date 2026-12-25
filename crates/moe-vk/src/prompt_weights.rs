//! The FP16 copies of the dense weights the prompt path reads, made from the weights of the
//! checkpoint instead of the packed ones (`moe serve --prompt-weights original`).
//!
//! The prompt path never reads the packed matrices of the trunk itself: it multiplies with FP16
//! copies of them ([`crate::prefill::f16::resident`]). Made from the packed rows these carry the
//! error of the packing. Here each value is that of the checkpoint, with the rounding of the vendor
//! for tensors that have FP8 block scales, rounded once to FP16. The copies are as large as before
//! and lie in the same order, so the same kernels read them in the same time. Rows that are written
//! still come from the packed matrices.
//!
//! A stored weight has 16 bits and few different block scales occur, so the conversion is a table
//! per scale ([`Table`]): made with the functions that define the formats, then only looked up.

use std::collections::BTreeMap;

use moe_format::numeric::fp8;
use moe_format::{WeightFormat as Stored, WeightView};

use crate::error::{Error, Result};
use crate::prefill::f16::direct_x::half;

/// How the values of a matrix lie in its copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// Strips of 64 columns, all rows of a strip after each other
    /// ([`crate::prefill::f16::pdense::weight`]).
    Strips,
    /// Blocks of 16 x 16, those of 16 rows after each other
    /// ([`crate::prefill::f16::pdense::weight_blocks`]).
    Blocks,
}

impl Order {
    /// Place of a value in a matrix of `rows` x `cols`.
    pub fn place(self, rows: usize, cols: usize, row: usize, col: usize) -> usize {
        match self {
            Order::Strips => (col / 64 * rows + row) * 64 + col % 64,
            Order::Blocks => (row / 16 * (cols / 16) + col / 16) * 256 + row % 16 * 16 + col % 16,
        }
    }
}

/// The FP16 number for each of the 65,536 stored BF16 numbers, for one block scale or none.
struct Table(Vec<u16>);

impl Table {
    fn new(scale: Option<f32>) -> Result<Table> {
        let mut values: Vec<f32> = (0..=u16::MAX)
            .map(|b| f32::from_bits(u32::from(b) << 16))
            .collect();
        if let Some(scale) = scale {
            let bad = |e| Error::Range(format!("block scale {scale:e}: {e}"));
            let all = values.len();
            let codes = fp8::encode_blocks(&values, &[scale], all).map_err(bad)?;
            fp8::decode_blocks(&codes, &[scale], all, &mut values).map_err(bad)?;
        }
        Ok(Table(values.into_iter().map(half).collect()))
    }
}

/// Makes the copies one after the other. Keeps the tables, since the same few scales occur in all
/// matrices, and the memory of the last copy.
#[derive(Default)]
pub struct Converter {
    known: BTreeMap<Option<u32>, usize>,
    tables: Vec<Table>,
    out: Vec<u16>,
}

/// Most tables: more scales than a real checkpoint has by far.
const MOST_TABLES: usize = 1024;

/// Values per block scale.
const BLOCK: usize = 32;

impl Converter {
    /// The table for a block scale, by its place.
    fn table(&mut self, scale: Option<f32>) -> Result<u16> {
        let key = scale.map(f32::to_bits);
        if let Some(at) = self.known.get(&key) {
            return Ok(*at as u16);
        }
        let at = self.tables.len();
        if at == MOST_TABLES {
            return Err(Error::Range("too many different block scales".into()));
        }
        self.tables.push(Table::new(scale)?);
        self.known.insert(key, at);
        Ok(at as u16)
    }

    /// The table of every block of a tensor; one for all without block scales.
    fn blocks(&mut self, view: &WeightView<'_>) -> Result<Vec<u16>> {
        match (view.format(), view.scales()) {
            (Stored::Bf16, None) => Ok(vec![self.table(None)?]),
            (Stored::Bf16Fp8Grid { block: BLOCK }, Some(scales)) => {
                let scales = scales.decode_f32();
                scales.into_iter().map(|s| self.table(Some(s))).collect()
            }
            _ => Err(Error::Range(format!(
                "`{}`: no BF16 weights with scales for 32 values or none",
                view.name()
            ))),
        }
    }

    /// The copy of matrices of the checkpoint stacked on top of each other, on `threads` threads.
    pub fn copy(
        &mut self,
        parts: &[&WeightView<'_>],
        order: Order,
        threads: usize,
    ) -> Result<&[u16]> {
        let bad = || Error::Range("a copy for prompts needs matrices of one width".into());
        let mut rows = 0;
        let mut cols = None;
        let mut list = Vec::new();
        for view in parts {
            let [r, c] = view.shape() else {
                return Err(bad());
            };
            if cols.is_some_and(|k| k != *c) || view.raw().len() != r * c * 2 {
                return Err(bad());
            }
            cols = Some(*c);
            list.push((rows, *r, view.raw(), self.blocks(view)?));
            rows += r;
        }
        let cols = cols.filter(|c| c.is_multiple_of(64)).ok_or_else(bad)?;
        if order == Order::Blocks && !rows.is_multiple_of(16) {
            return Err(bad());
        }
        // Every value is written below; what the last copy left does not matter.
        self.out.resize(rows * cols, 0);
        let (out, tables) = (&mut self.out, &self.tables);
        // What lies together: a strip, or the blocks of 16 rows.
        let piece = match order {
            Order::Strips => rows * 64,
            Order::Blocks => 16 * cols,
        };
        let per = (rows * cols / piece).div_ceil(threads.max(1)).max(1);
        let list = &list;
        std::thread::scope(|scope| {
            for (t, chunk) in out.chunks_mut(per * piece).enumerate() {
                scope.spawn(move || {
                    for (i, out) in chunk.chunks_exact_mut(piece).enumerate() {
                        let i = t * per + i;
                        // Rows and columns of the piece.
                        let (r0, rn, c0, cn) = match order {
                            Order::Strips => (0, rows, i * 64, 64),
                            Order::Blocks => (i * 16, 16, 0, cols),
                        };
                        for (first, n, raw, blocks) in list {
                            for r in r0.max(*first)..(r0 + rn).min(first + n) {
                                let from = (r - first) * cols + c0;
                                let row = &raw[from * 2..(from + cn) * 2];
                                for (b, stored) in
                                    row.as_chunks::<{ BLOCK * 2 }>().0.iter().enumerate()
                                {
                                    let of = blocks.get(from / BLOCK + b).unwrap_or(&blocks[0]);
                                    let table = &tables[usize::from(*of)].0;
                                    let value =
                                        |s: &[u8; 2]| table[usize::from(u16::from_le_bytes(*s))];
                                    let stored = stored.as_chunks::<2>().0;
                                    match order {
                                        Order::Strips => {
                                            let at = r * 64 + b * BLOCK;
                                            let to = &mut out[at..at + BLOCK];
                                            to.iter_mut()
                                                .zip(stored)
                                                .for_each(|(o, s)| *o = value(s));
                                        }
                                        Order::Blocks => {
                                            for (k, stored) in
                                                stored.as_chunks::<16>().0.iter().enumerate()
                                            {
                                                let at = (b * 2 + k) * 256 + (r - r0) * 16;
                                                let to = &mut out[at..at + 16];
                                                to.iter_mut()
                                                    .zip(stored)
                                                    .for_each(|(o, s)| *o = value(s));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
        Ok(&self.out)
    }
}

/// A copy with where it comes from: placement and name of the matrix, its parts in the checkpoint,
/// order, values, and the seconds of the conversion.
pub type Take<'t> =
    dyn FnMut((usize, &str), &[&WeightView<'_>], Order, &[u16], f64) -> Result<()> + 't;

/// The bytes of a copy as they lie in a buffer.
pub fn bytes(copy: &[u16]) -> std::borrow::Cow<'_, [u8]> {
    if cfg!(target_endian = "little") {
        // SAFETY: two plain bytes per number, in the order of this little-endian host; the slice
        // lives as long as `copy`.
        std::borrow::Cow::Borrowed(unsafe {
            std::slice::from_raw_parts(copy.as_ptr().cast::<u8>(), copy.len() * 2)
        })
    } else {
        std::borrow::Cow::Owned(copy.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_table_has_the_rounded_number_of_every_stored_one() {
        for scale in [None, Some(1.0), Some(2f32.powi(-9)), Some(2f32.powi(-20))] {
            let table = Table::new(scale).unwrap();
            for b in 0..=u16::MAX {
                let mut v = [f32::from_bits(u32::from(b) << 16)];
                if v[0].is_nan() {
                    continue;
                }
                if let Some(s) = scale {
                    let codes = fp8::encode_blocks(&v, &[s], 1).unwrap();
                    fp8::decode_blocks(&codes, &[s], 1, &mut v).unwrap();
                }
                let want = moe_twin::pvariant::fp16(v[0]);
                assert_eq!(table.0[usize::from(b)], half(want), "{b:04x} {scale:?}");
            }
        }
        assert!(Table::new(Some(0.0)).is_err() && Table::new(Some(f32::NAN)).is_err());
    }

    #[test]
    fn every_value_has_a_place_of_its_own() {
        for order in [Order::Strips, Order::Blocks] {
            let (rows, cols) = (48, 192);
            let mut seen = vec![false; rows * cols];
            for r in 0..rows {
                for c in 0..cols {
                    let at = order.place(rows, cols, r, c);
                    assert!(!std::mem::replace(&mut seen[at], true), "{order:?} {r} {c}");
                }
            }
        }
    }
}
