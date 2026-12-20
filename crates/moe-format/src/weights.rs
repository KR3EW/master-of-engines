//! A uniform view of one logical weight tensor.
//!
//! Checkpoints store weights in several ways:
//!
//! | Stored as | Companion tensor | [`WeightFormat`] |
//! |---|---|---|
//! | `BF16` | none | [`Bf16`](WeightFormat::Bf16) |
//! | `BF16` | `<base>.qscale_weight`, `F32`, one scale per block along the last axis | [`Bf16Fp8Grid`](WeightFormat::Bf16Fp8Grid) |
//! | `U8`, two 4-bit codes per byte | `<base>.weight_scale`, `U8`, one E8M0 scale per 32 values | [`Mxfp4`](WeightFormat::Mxfp4) |
//! | `F32`, `F16` | none | [`F32`](WeightFormat::F32), [`F16`](WeightFormat::F16) |
//!
//! where the weight itself is called `<base>.weight`. A [`WeightView`] ties a weight to its scale
//! tensor, reports the logical shape (for MXFP4 twice the stored column count) and hands out
//! either the raw bytes, for fast kernels that work on the stored format, or decoded `f32`
//! values, for reference computations.

use crate::catalog::{Catalog, TensorView};
use crate::error::{Error, FormatError, Result};
use crate::numeric::{bf16, e8m0, f16, f32le, fp8, mxfp4};
use crate::safetensors::Dtype;

/// Suffix of a weight tensor that can have a scale companion.
pub const WEIGHT_SUFFIX: &str = ".weight";

/// Suffix that replaces [`WEIGHT_SUFFIX`] in the name of an MXFP4 block scale tensor.
pub const MXFP4_SCALE_SUFFIX: &str = ".weight_scale";

/// Suffix that replaces [`WEIGHT_SUFFIX`] in the name of an FP8 grid scale tensor.
pub const FP8_SCALE_SUFFIX: &str = ".qscale_weight";

/// How a logical weight is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightFormat {
    /// Plain bfloat16.
    Bf16,
    /// bfloat16 values accompanied by `F32` block scales that describe an FP8 (E4M3) grid.
    ///
    /// The `BF16` values are the final weights; the scales tell how to re-express them as
    /// `E4M3(code) * scale`. See [`fp8`].
    Bf16Fp8Grid {
        /// Number of consecutive elements along the last axis that share a scale.
        block: usize,
    },
    /// Packed MXFP4: 4-bit E2M1 codes with one E8M0 scale per 32 elements. See [`mxfp4`].
    Mxfp4,
    /// Plain IEEE 754 binary32.
    F32,
    /// Plain IEEE 754 binary16.
    F16,
    /// Any other dtype. Raw access works, decoding to `f32` does not.
    Other(Dtype),
}

impl WeightFormat {
    /// Short lower-case label, used in reports (`"bf16"`, `"bf16+fp8-scales"`, `"mxfp4"`, ...).
    pub fn label(&self) -> String {
        match self {
            WeightFormat::Bf16 => "bf16".to_string(),
            WeightFormat::Bf16Fp8Grid { .. } => "bf16+fp8-scales".to_string(),
            WeightFormat::Mxfp4 => "mxfp4".to_string(),
            WeightFormat::F32 => "f32".to_string(),
            WeightFormat::F16 => "f16".to_string(),
            WeightFormat::Other(dtype) => format!("raw-{}", dtype.name().to_ascii_lowercase()),
        }
    }
}

/// What the entries of a scale tensor are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScaleKind {
    /// One byte per block, value `2^(byte - 127)`. See [`e8m0`].
    E8m0,
    /// One little-endian `f32` per block.
    F32,
}

/// The scale tensor that belongs to a weight.
#[derive(Clone, Copy, Debug)]
pub struct ScaleView<'a> {
    kind: ScaleKind,
    block: usize,
    tensor: TensorView<'a>,
}

impl<'a> ScaleView<'a> {
    /// Encoding of the scales.
    pub fn kind(&self) -> ScaleKind {
        self.kind
    }

    /// Number of consecutive weight elements along the last axis that share one scale.
    pub fn block(&self) -> usize {
        self.block
    }

    /// Name of the scale tensor.
    pub fn name(&self) -> &'a str {
        self.tensor.name()
    }

    /// Shape of the scale tensor: the weight shape with the last axis divided by the block size.
    pub fn shape(&self) -> &'a [usize] {
        self.tensor.shape()
    }

    /// Raw bytes of the scale tensor.
    pub fn raw(&self) -> &'a [u8] {
        self.tensor.data()
    }

    /// The underlying stored tensor.
    pub fn tensor(&self) -> TensorView<'a> {
        self.tensor
    }

    /// Decodes all scales to `f32`.
    pub fn decode_f32(&self) -> Vec<f32> {
        match self.kind {
            ScaleKind::E8m0 => self.raw().iter().map(|&code| e8m0::to_f32(code)).collect(),
            ScaleKind::F32 => {
                let quads = self.raw().as_chunks::<4>().0;
                quads.iter().map(|b| f32::from_le_bytes(*b)).collect()
            }
        }
    }
}

/// A weight re-expressed as block-scaled FP8, see [`WeightView::to_fp8`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fp8Weights {
    /// One E4M3 code per weight element, row-major.
    pub codes: Vec<u8>,
    /// One E8M0 scale per block.
    pub scales: Vec<u8>,
    /// Number of elements that share a scale.
    pub block: usize,
    /// Number of elements whose stored value is not exactly `E4M3(code) * scale`. Zero means the
    /// conversion is lossless.
    pub off_grid: usize,
}

/// One logical weight tensor together with its scales.
#[derive(Clone, Debug)]
pub struct WeightView<'a> {
    tensor: TensorView<'a>,
    format: WeightFormat,
    shape: Vec<usize>,
    scales: Option<ScaleView<'a>>,
}

/// Names of the possible scale companions of a weight: `(mxfp4 scale, fp8 scale)`.
///
/// `None` if the name does not end in [`WEIGHT_SUFFIX`].
pub fn scale_names(weight_name: &str) -> Option<(String, String)> {
    let base = weight_name.strip_suffix(WEIGHT_SUFFIX)?;
    Some((
        format!("{base}{MXFP4_SCALE_SUFFIX}"),
        format!("{base}{FP8_SCALE_SUFFIX}"),
    ))
}

/// If `name` is a scale tensor, returns the name of its weight and the scale encoding.
pub fn weight_of_scale(name: &str) -> Option<(String, ScaleKind)> {
    if let Some(base) = name.strip_suffix(MXFP4_SCALE_SUFFIX) {
        Some((format!("{base}{WEIGHT_SUFFIX}"), ScaleKind::E8m0))
    } else {
        name.strip_suffix(FP8_SCALE_SUFFIX)
            .map(|base| (format!("{base}{WEIGHT_SUFFIX}"), ScaleKind::F32))
    }
}

impl<'a> WeightView<'a> {
    /// Looks up a weight and, by naming convention, its scale tensor.
    ///
    /// Fails if the tensor does not exist or if weight and scales do not fit together.
    pub fn new(catalog: &'a Catalog, name: &str) -> Result<Self> {
        let tensor = catalog.tensor(name)?;
        let (mxfp4_scale, fp8_scale) = match scale_names(name) {
            Some((mxfp4_name, fp8_name)) => (catalog.get(&mxfp4_name), catalog.get(&fp8_name)),
            None => (None, None),
        };
        Self::from_parts(tensor, mxfp4_scale, fp8_scale)
    }

    /// Builds a view from a weight tensor and its optional scale tensors.
    ///
    /// At most one of the two scale tensors may be given. Dtypes and shapes are validated:
    ///
    /// - MXFP4: weight and scales are `U8`, equal leading dimensions, and the weight's last
    ///   dimension is 16 times the scale's (two codes per byte, 32 codes per scale);
    /// - FP8 grid: weight is `BF16`, scales are `F32`, equal leading dimensions, and the weight's
    ///   last dimension is a positive multiple of the scale's.
    pub fn from_parts(
        tensor: TensorView<'a>,
        mxfp4_scale: Option<TensorView<'a>>,
        fp8_scale: Option<TensorView<'a>>,
    ) -> Result<Self> {
        let error = |message: String| Error::Weight {
            name: tensor.name().to_string(),
            message,
        };
        let stored = tensor.shape();
        let leading_match = |scale: &TensorView<'_>| {
            let s = scale.shape();
            !stored.is_empty()
                && s.len() == stored.len()
                && s[..s.len() - 1] == stored[..stored.len() - 1]
        };
        match (mxfp4_scale, fp8_scale) {
            (Some(_), Some(_)) => Err(error(
                "has both an MXFP4 scale tensor and an FP8 scale tensor".to_string(),
            )),
            (Some(scale), None) => {
                if tensor.dtype() != Dtype::U8 || scale.dtype() != Dtype::U8 {
                    return Err(error(format!(
                        "MXFP4 needs U8 data and U8 scales, found {} and {}",
                        tensor.dtype(),
                        scale.dtype()
                    )));
                }
                if !leading_match(&scale) {
                    return Err(error(format!(
                        "shape {:?} does not match scale shape {:?}",
                        stored,
                        scale.shape()
                    )));
                }
                let packed_cols = stored[stored.len() - 1];
                let scale_cols = scale.shape()[stored.len() - 1];
                if scale_cols.checked_mul(mxfp4::BYTES_PER_BLOCK) != Some(packed_cols) {
                    return Err(error(format!(
                        "last dimension {packed_cols} (packed) is not {} times the scale's last \
                         dimension {scale_cols}",
                        mxfp4::BYTES_PER_BLOCK
                    )));
                }
                let mut shape = stored.to_vec();
                let last = shape.len() - 1;
                shape[last] = match packed_cols.checked_mul(2) {
                    Some(cols) => cols,
                    None => return Err(error("shape overflows".to_string())),
                };
                Ok(WeightView {
                    tensor,
                    format: WeightFormat::Mxfp4,
                    shape,
                    scales: Some(ScaleView {
                        kind: ScaleKind::E8m0,
                        block: mxfp4::BLOCK,
                        tensor: scale,
                    }),
                })
            }
            (None, Some(scale)) => {
                if tensor.dtype() != Dtype::Bf16 || scale.dtype() != Dtype::F32 {
                    return Err(error(format!(
                        "an FP8 grid needs BF16 data and F32 scales, found {} and {}",
                        tensor.dtype(),
                        scale.dtype()
                    )));
                }
                if !leading_match(&scale) {
                    return Err(error(format!(
                        "shape {:?} does not match scale shape {:?}",
                        stored,
                        scale.shape()
                    )));
                }
                let cols = stored[stored.len() - 1];
                let scale_cols = scale.shape()[stored.len() - 1];
                if cols == 0 || scale_cols == 0 || !cols.is_multiple_of(scale_cols) {
                    return Err(error(format!(
                        "last dimension {cols} is not a positive multiple of the scale's last \
                         dimension {scale_cols}"
                    )));
                }
                let block = cols / scale_cols;
                Ok(WeightView {
                    tensor,
                    format: WeightFormat::Bf16Fp8Grid { block },
                    shape: stored.to_vec(),
                    scales: Some(ScaleView {
                        kind: ScaleKind::F32,
                        block,
                        tensor: scale,
                    }),
                })
            }
            (None, None) => {
                let format = match tensor.dtype() {
                    Dtype::Bf16 => WeightFormat::Bf16,
                    Dtype::F32 => WeightFormat::F32,
                    Dtype::F16 => WeightFormat::F16,
                    other => WeightFormat::Other(other),
                };
                Ok(WeightView {
                    tensor,
                    format,
                    shape: stored.to_vec(),
                    scales: None,
                })
            }
        }
    }

    /// Name of the weight tensor.
    pub fn name(&self) -> &'a str {
        self.tensor.name()
    }

    /// Storage format.
    pub fn format(&self) -> WeightFormat {
        self.format
    }

    /// Logical shape. Differs from the stored shape for MXFP4, where one stored byte holds two
    /// elements.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Shape of the stored tensor.
    pub fn stored_shape(&self) -> &'a [usize] {
        self.tensor.shape()
    }

    /// Dtype of the stored tensor.
    pub fn stored_dtype(&self) -> Dtype {
        self.tensor.dtype()
    }

    /// Number of logical elements (parameters).
    pub fn num_elements(&self) -> usize {
        match self.format {
            WeightFormat::Mxfp4 => self.tensor.data().len() * 2,
            _ => self.tensor.num_elements(),
        }
    }

    /// The raw stored bytes of the weight, a slice of the file mapping.
    pub fn raw(&self) -> &'a [u8] {
        self.tensor.data()
    }

    /// The stored weight tensor.
    pub fn tensor(&self) -> TensorView<'a> {
        self.tensor
    }

    /// The scale tensor, if the format has one.
    pub fn scales(&self) -> Option<&ScaleView<'a>> {
        self.scales.as_ref()
    }

    /// Stored bytes of the weight plus its scales.
    pub fn stored_bytes(&self) -> usize {
        self.raw().len() + self.scales.map_or(0, |s| s.raw().len())
    }

    fn weight_error(&self, message: impl Into<String>) -> Error {
        Error::Weight {
            name: self.name().to_string(),
            message: message.into(),
        }
    }

    /// Decodes the whole weight to `f32`, row-major in the logical shape.
    ///
    /// The result holds [`WeightView::num_elements`] values; mind the size for large tensors and
    /// prefer [`WeightView::decode_rows_into`] for partial access. For
    /// [`WeightFormat::Bf16Fp8Grid`] the values are the stored `BF16` values (the scales are a
    /// grid, not a factor).
    pub fn decode_f32(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; self.num_elements()];
        self.decode_f32_into(&mut out)?;
        Ok(out)
    }

    /// Decodes the whole weight into `out`, which must have [`WeightView::num_elements`] entries.
    pub fn decode_f32_into(&self, out: &mut [f32]) -> Result<()> {
        let scales = self.scales.map(|s| s.raw()).unwrap_or(&[]);
        self.decode_bytes(self.raw(), scales, out)
    }

    /// Decodes `rows` consecutive rows starting at `first_row`.
    ///
    /// A row is one index of the first axis. `out` must have `rows * row_len` entries, where
    /// `row_len` is the product of the remaining dimensions. This is the cheap way to read a few
    /// embedding rows or to walk a large matrix without one huge allocation.
    pub fn decode_rows_into(&self, first_row: usize, rows: usize, out: &mut [f32]) -> Result<()> {
        let Some((&row_count, rest)) = self.shape.split_first() else {
            return Err(self.weight_error("a scalar has no rows"));
        };
        let row_len: usize = rest.iter().product();
        let end = first_row
            .checked_add(rows)
            .filter(|&end| end <= row_count)
            .ok_or_else(|| {
                self.weight_error(format!(
                    "rows {first_row}..{} out of range, the tensor has {row_count} rows",
                    first_row.saturating_add(rows)
                ))
            })?;
        let (bytes_per_row, scale_bytes_per_row) = match self.format {
            WeightFormat::Bf16 | WeightFormat::Bf16Fp8Grid { .. } | WeightFormat::F16 => {
                (row_len * 2, 0)
            }
            WeightFormat::F32 => (row_len * 4, 0),
            WeightFormat::Mxfp4 => {
                if !row_len.is_multiple_of(mxfp4::BLOCK) {
                    return Err(self.weight_error(
                        "rows of an MXFP4 tensor must hold a multiple of 32 elements",
                    ));
                }
                (row_len / 2, row_len / mxfp4::BLOCK)
            }
            WeightFormat::Other(_) => (0, 0),
        };
        let data = self
            .raw()
            .get(first_row * bytes_per_row..end * bytes_per_row)
            .ok_or_else(|| self.weight_error("row range exceeds the stored data"))?;
        let scales = match self.format {
            WeightFormat::Mxfp4 => self
                .scales
                .map(|s| s.raw())
                .unwrap_or(&[])
                .get(first_row * scale_bytes_per_row..end * scale_bytes_per_row)
                .ok_or_else(|| self.weight_error("row range exceeds the stored scales"))?,
            _ => &[],
        };
        self.decode_bytes(data, scales, out)
    }

    fn decode_bytes(&self, data: &[u8], mxfp4_scales: &[u8], out: &mut [f32]) -> Result<()> {
        match self.format {
            WeightFormat::Bf16 | WeightFormat::Bf16Fp8Grid { .. } => bf16::decode(data, out)?,
            WeightFormat::F16 => f16::decode(data, out)?,
            WeightFormat::F32 => f32le::decode(data, out)?,
            WeightFormat::Mxfp4 => mxfp4::decode(data, mxfp4_scales, out)?,
            WeightFormat::Other(dtype) => {
                return Err(self.weight_error(format!("dtype {dtype} cannot be decoded to f32")));
            }
        }
        Ok(())
    }

    /// Re-expresses a [`WeightFormat::Bf16Fp8Grid`] weight as E4M3 codes with E8M0 block scales.
    ///
    /// Each stored value is divided by the scale of its block and rounded to the nearest E4M3
    /// code (saturating at ±448). [`Fp8Weights::off_grid`] counts the elements for which this is
    /// not exact. Fails for other formats and if a scale is not a power of two in the E8M0 range.
    pub fn to_fp8(&self) -> Result<Fp8Weights> {
        let (WeightFormat::Bf16Fp8Grid { block }, Some(scale_view)) = (self.format, self.scales)
        else {
            return Err(self.weight_error("has no FP8 block scales"));
        };
        let scales_f32 = scale_view.decode_f32();
        let mut scales = Vec::with_capacity(scales_f32.len());
        for (index, &scale) in scales_f32.iter().enumerate() {
            scales.push(e8m0::from_f32(scale).ok_or(FormatError::InvalidScale { block: index })?);
        }
        let values = self.decode_f32()?;
        let codes = fp8::encode_blocks(&values, &scales_f32, block)?;
        let mut off_grid = 0;
        for ((codes, &scale), values) in codes
            .chunks_exact(block)
            .zip(&scales_f32)
            .zip(values.chunks_exact(block))
        {
            for (&code, &value) in codes.iter().zip(values) {
                if (fp8::e4m3_to_f32(code) * scale).to_bits() != value.to_bits() {
                    off_grid += 1;
                }
            }
        }
        Ok(Fp8Weights {
            codes,
            scales,
            block,
            off_grid,
        })
    }
}
