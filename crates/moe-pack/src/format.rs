//! Target formats of a repacked tensor and their exact storage layout.
//!
//! Every format is a *block format*: 32 consecutive elements of a row share one scale. A packed
//! tensor consists of two planes, each a matrix with a fixed row stride that is a multiple of 64
//! bytes:
//!
//! - the **code plane**: per row, `blocks_per_row` blocks of a fixed number of bytes;
//! - the **scale plane**: per row, `blocks_per_row` scales of a fixed number of bytes.
//!
//! A row whose length is not a multiple of 32 is padded with zero elements up to the next block
//! boundary. All formats decode by arithmetic alone: no per-element table lookups.

use serde::{Deserialize, Serialize};

use crate::error::{Error, Result};

/// Number of elements that share a scale, in every format.
pub const BLOCK: usize = 32;

/// Row strides of both planes are multiples of this many bytes.
pub const ROW_ALIGN: usize = 64;

/// Planes start at multiples of this many bytes inside a cache file.
pub const DATA_ALIGN: u64 = 4096;

/// Target format of one tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PackFormat {
    /// Not repacked. The engine reads the tensor from the source checkpoint.
    #[serde(rename = "keep")]
    Keep,
    /// The vendor's FP8 grid: one E4M3 code per element, one E8M0 exponent per block. Only for
    /// tensors that ship with `qscale_weight` scales. 8.25 bits per weight.
    #[serde(rename = "fp8-e4m3")]
    Fp8E4m3,
    /// Signed 8-bit integers times a BF16 block scale. 8.5 bits per weight.
    #[serde(rename = "int8")]
    Int8,
    /// Signed 6-bit integers times a BF16 block scale. 6.5 bits per weight.
    #[serde(rename = "int6")]
    Int6,
    /// Signed 5-bit integers times a BF16 block scale. 5.5 bits per weight.
    #[serde(rename = "int5")]
    Int5,
    /// Signed 4-bit integers times a BF16 block scale. 4.5 bits per weight.
    #[serde(rename = "int4")]
    Int4,
    /// MXFP4 as used by the routed experts: E2M1 codes, one E8M0 exponent per block. 4.25 bits
    /// per weight.
    #[serde(rename = "mxfp4")]
    Mxfp4,
}

impl PackFormat {
    /// Every format, in the order of decreasing size.
    pub const ALL: [PackFormat; 7] = [
        PackFormat::Keep,
        PackFormat::Fp8E4m3,
        PackFormat::Int8,
        PackFormat::Int6,
        PackFormat::Int5,
        PackFormat::Int4,
        PackFormat::Mxfp4,
    ];

    /// The formats that produce packed data (everything except [`PackFormat::Keep`]).
    pub const PACKED: [PackFormat; 6] = [
        PackFormat::Fp8E4m3,
        PackFormat::Int8,
        PackFormat::Int6,
        PackFormat::Int5,
        PackFormat::Int4,
        PackFormat::Mxfp4,
    ];

    /// Stable label, also used in recipes and in the cache header.
    pub fn label(self) -> &'static str {
        match self {
            PackFormat::Keep => "keep",
            PackFormat::Fp8E4m3 => "fp8-e4m3",
            PackFormat::Int8 => "int8",
            PackFormat::Int6 => "int6",
            PackFormat::Int5 => "int5",
            PackFormat::Int4 => "int4",
            PackFormat::Mxfp4 => "mxfp4",
        }
    }

    /// Inverse of [`PackFormat::label`].
    pub fn from_label(label: &str) -> Option<Self> {
        PackFormat::ALL.into_iter().find(|f| f.label() == label)
    }

    /// Bits per element of the integer formats, `None` for the others.
    pub fn int_bits(self) -> Option<u32> {
        match self {
            PackFormat::Int8 => Some(8),
            PackFormat::Int6 => Some(6),
            PackFormat::Int5 => Some(5),
            PackFormat::Int4 => Some(4),
            _ => None,
        }
    }

    /// Bits per element in the code plane; 0 for [`PackFormat::Keep`].
    pub fn code_bits(self) -> u32 {
        match self {
            PackFormat::Keep => 0,
            PackFormat::Fp8E4m3 => 8,
            PackFormat::Mxfp4 => 4,
            other => other.int_bits().unwrap_or(0),
        }
    }

    /// Bytes of one block of 32 elements in the code plane. Always a multiple of 4, so a block
    /// is a whole number of little-endian 32-bit words.
    pub fn code_bytes_per_block(self) -> usize {
        self.code_bits() as usize * BLOCK / 8
    }

    /// Bytes of one block scale: 1 for E8M0 exponents, 2 for BF16 scales, 0 for `Keep`.
    pub fn scale_bytes_per_block(self) -> usize {
        match self {
            PackFormat::Keep => 0,
            PackFormat::Fp8E4m3 | PackFormat::Mxfp4 => 1,
            _ => 2,
        }
    }

    /// Nominal bits per weight including the scales, without row padding.
    pub fn bits_per_weight(self) -> f64 {
        self.code_bits() as f64 + self.scale_bytes_per_block() as f64 * 8.0 / BLOCK as f64
    }
}

impl std::fmt::Display for PackFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

/// Exact storage layout of one packed tensor.
///
/// A tensor of shape `[d0, .., dn]` is treated as a matrix of `d0 * .. * d(n-1)` rows of `dn`
/// elements; a one-dimensional tensor is a single row, a scalar a single element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// Format the layout belongs to.
    pub format: PackFormat,
    /// Number of rows.
    pub rows: usize,
    /// Number of logical elements per row.
    pub cols: usize,
    /// Blocks per row: `ceil(cols / 32)`.
    pub blocks_per_row: usize,
    /// Used bytes of one row of the code plane.
    pub code_row_bytes: usize,
    /// Distance between two rows of the code plane, a multiple of 64.
    pub code_row_stride: usize,
    /// Used bytes of one row of the scale plane.
    pub scale_row_bytes: usize,
    /// Distance between two rows of the scale plane, a multiple of 64.
    pub scale_row_stride: usize,
}

impl Layout {
    /// Computes the layout of a tensor of the given shape. Fails for [`PackFormat::Keep`] and
    /// if a size overflows.
    pub fn new(format: PackFormat, shape: &[usize]) -> Result<Self> {
        if format == PackFormat::Keep {
            return Err(Error::Codec(
                "format `keep` has no packed layout".to_string(),
            ));
        }
        let overflow = || Error::Codec(format!("shape {shape:?} overflows the address space"));
        let (rows, cols) = match shape.split_last() {
            None => (1usize, 1usize),
            Some((&cols, leading)) => {
                let mut rows = 1usize;
                for &dim in leading {
                    rows = rows.checked_mul(dim).ok_or_else(overflow)?;
                }
                (rows, cols)
            }
        };
        let blocks_per_row = cols.div_ceil(BLOCK);
        let code_row_bytes = blocks_per_row
            .checked_mul(format.code_bytes_per_block())
            .ok_or_else(overflow)?;
        let scale_row_bytes = blocks_per_row
            .checked_mul(format.scale_bytes_per_block())
            .ok_or_else(overflow)?;
        let code_row_stride = code_row_bytes
            .checked_next_multiple_of(ROW_ALIGN)
            .ok_or_else(overflow)?;
        let scale_row_stride = scale_row_bytes
            .checked_next_multiple_of(ROW_ALIGN)
            .ok_or_else(overflow)?;
        let layout = Layout {
            format,
            rows,
            cols,
            blocks_per_row,
            code_row_bytes,
            code_row_stride,
            scale_row_bytes,
            scale_row_stride,
        };
        // Make sure the plane sizes and the element count are representable.
        rows.checked_mul(code_row_stride).ok_or_else(overflow)?;
        rows.checked_mul(scale_row_stride).ok_or_else(overflow)?;
        rows.checked_mul(blocks_per_row)
            .and_then(|blocks| blocks.checked_mul(BLOCK))
            .ok_or_else(overflow)?;
        Ok(layout)
    }

    /// Number of logical elements.
    pub fn elements(&self) -> usize {
        self.rows * self.cols
    }

    /// Bytes of the code plane (rows times stride).
    pub fn code_len(&self) -> usize {
        self.rows * self.code_row_stride
    }

    /// Bytes of the scale plane (rows times stride).
    pub fn scale_len(&self) -> usize {
        self.rows * self.scale_row_stride
    }

    /// Bytes of both planes together, without the alignment between planes in a cache file.
    pub fn packed_len(&self) -> u64 {
        self.code_len() as u64 + self.scale_len() as u64
    }
}

/// Rounds `value` up to the next multiple of [`DATA_ALIGN`].
pub(crate) fn align_data(value: u64) -> Option<u64> {
    value.checked_next_multiple_of(DATA_ALIGN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_round_trip() {
        for format in PackFormat::ALL {
            assert_eq!(PackFormat::from_label(format.label()), Some(format));
            let json = serde_json::to_string(&format).unwrap();
            assert_eq!(json, format!("\"{}\"", format.label()));
            assert_eq!(serde_json::from_str::<PackFormat>(&json).unwrap(), format);
        }
        assert_eq!(PackFormat::from_label("int7"), None);
    }

    #[test]
    fn bits_per_weight() {
        assert_eq!(PackFormat::Fp8E4m3.bits_per_weight(), 8.25);
        assert_eq!(PackFormat::Int8.bits_per_weight(), 8.5);
        assert_eq!(PackFormat::Int6.bits_per_weight(), 6.5);
        assert_eq!(PackFormat::Int5.bits_per_weight(), 5.5);
        assert_eq!(PackFormat::Int4.bits_per_weight(), 4.5);
        assert_eq!(PackFormat::Mxfp4.bits_per_weight(), 4.25);
        for format in PackFormat::PACKED {
            assert_eq!(format.code_bytes_per_block() % 4, 0, "{format}");
        }
    }

    #[test]
    fn layout_by_hand() {
        // 3 rows of 100 elements: 4 blocks per row.
        let layout = Layout::new(PackFormat::Int5, &[3, 100]).unwrap();
        assert_eq!(layout.blocks_per_row, 4);
        assert_eq!(layout.code_row_bytes, 80);
        assert_eq!(layout.code_row_stride, 128);
        assert_eq!(layout.scale_row_bytes, 8);
        assert_eq!(layout.scale_row_stride, 64);
        assert_eq!(layout.code_len(), 384);
        assert_eq!(layout.scale_len(), 192);
        assert_eq!(layout.elements(), 300);

        let layout = Layout::new(PackFormat::Fp8E4m3, &[2, 4, 64]).unwrap();
        assert_eq!((layout.rows, layout.cols), (8, 64));
        assert_eq!(layout.code_row_stride, 64);
        assert_eq!(layout.scale_row_stride, 64);

        let layout = Layout::new(PackFormat::Mxfp4, &[7]).unwrap();
        assert_eq!((layout.rows, layout.cols, layout.blocks_per_row), (1, 7, 1));
        let layout = Layout::new(PackFormat::Int8, &[]).unwrap();
        assert_eq!((layout.rows, layout.cols), (1, 1));
        let layout = Layout::new(PackFormat::Int8, &[0, 32]).unwrap();
        assert_eq!(layout.packed_len(), 0);
    }

    #[test]
    fn layout_rejects_overflow_and_keep() {
        assert!(Layout::new(PackFormat::Keep, &[2, 2]).is_err());
        assert!(Layout::new(PackFormat::Int8, &[usize::MAX, usize::MAX]).is_err());
        assert!(Layout::new(PackFormat::Int8, &[usize::MAX / 2, 64]).is_err());
        assert!(Layout::new(PackFormat::Int8, &[2, usize::MAX]).is_err());
    }
}
