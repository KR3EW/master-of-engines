//! Planning and writing a pack cache.
//!
//! Planning needs only the headers of the checkpoint: the size of every packed tensor follows
//! from its shape and format, so the complete file layout (parts, offsets, header length) is
//! known before a single weight is read. Packing then goes tensor by tensor; within a tensor
//! the rows are processed in parallel chunks. Memory use is bounded by the largest packed
//! tensor plus one chunk of `f32` values per thread.

use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use moe_format::mistral::{Group, TensorKind, classify};
use moe_format::numeric::fp8;
use moe_format::weights::ScaleKind;
use moe_format::{MistralCheckpoint, WeightFormat, WeightView};
use rayon::prelude::*;
use serde::Serialize;

use crate::cache::{Header, PREAMBLE_LEN, TensorEntry, encode_preamble, header_json, plane_digest};
use crate::codec::{self, ScaleSearch};
use crate::digest::{Digest, FingerprintMode};
use crate::error::{Error, Result};
use crate::format::{BLOCK, Layout, PackFormat, SCALE_EXP_RANGE, align_data, scale_exp_for};
use crate::key::{CacheKey, cache_file_name};
use crate::recipe::{Recipe, TensorClass, TensorTraits};
use crate::report::{ErrorStats, RecipeReport, TensorReport};
use crate::sources;

/// Largest part file by default: 4 GiB, so that the data region of a part fits one GPU buffer.
pub const DEFAULT_MAX_PART_BYTES: u64 = 4 << 30;

/// Options of [`pack_checkpoint`]. None of them changes the packed bytes of a tensor.
#[derive(Clone, Copy, Debug)]
pub struct PackOptions {
    /// Upper bound for the size of one part file.
    pub max_part_bytes: u64,
    /// Decode every packed chunk again and fill the error measures of the report.
    pub measure: bool,
    /// How the weight files are fingerprinted for the cache key.
    pub fingerprint: FingerprintMode,
    /// Number of elements one worker handles at a time (rounded to whole rows).
    pub chunk_elements: usize,
}

impl Default for PackOptions {
    fn default() -> Self {
        PackOptions {
            max_part_bytes: DEFAULT_MAX_PART_BYTES,
            measure: true,
            fingerprint: FingerprintMode::Quick,
            chunk_elements: 1 << 18,
        }
    }
}

/// A tensor that will be packed.
#[derive(Clone, Debug, Serialize)]
pub struct PlannedTensor {
    /// Name of the weight tensor.
    pub name: String,
    /// Precision class.
    pub class: TensorClass,
    /// Accounting group.
    pub group: Group,
    /// Target format.
    pub format: PackFormat,
    /// Logical shape.
    pub shape: Vec<usize>,
    /// Storage layout.
    #[serde(skip)]
    pub layout: Layout,
    /// Number of weights.
    pub elements: u64,
    /// Bytes of the weight in the checkpoint (without an FP8 scale sidecar).
    pub source_bytes: u64,
    /// Index of the part file.
    pub part: usize,
    /// Offset of the code plane in the data region of the part.
    pub code_offset: u64,
    /// Offset of the scale plane in the data region of the part.
    pub scale_offset: u64,
}

/// Geometry of one part file.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct PartPlan {
    /// Index of the first tensor of the part in [`PackPlan::tensors`].
    pub first: usize,
    /// Number of tensors in the part.
    pub count: usize,
    /// Length of the header JSON.
    pub header_len: u64,
    /// Offset of the data region.
    pub data_offset: u64,
    /// Length of the data region.
    pub data_len: u64,
    /// Length of the file.
    pub file_len: u64,
}

/// Bytes of one group, class and format before and after the recipe, kept tensors included.
#[derive(Clone, Copy, Debug, Serialize)]
pub struct ClassSize {
    /// Accounting group of `moe-format` (separates trunk, MTP head, image branch).
    pub group: Group,
    /// Precision class.
    pub class: TensorClass,
    /// Format the recipe assigns.
    pub format: PackFormat,
    /// Number of tensors.
    pub tensors: u64,
    /// Number of weights.
    pub elements: u64,
    /// Bytes in the checkpoint (weights and MXFP4 scales, without FP8 scale sidecars).
    pub source_bytes: u64,
    /// Bytes the engine reads with this recipe: the packed planes, or the source bytes of a
    /// kept tensor.
    pub recipe_bytes: u64,
}

/// The complete layout of a cache, computed from headers alone.
#[derive(Clone, Debug)]
pub struct PackPlan {
    /// Key of the cache.
    pub key: CacheKey,
    /// The recipe.
    pub recipe: Recipe,
    /// The tensors to pack, in file order (sorted by name).
    pub tensors: Vec<PlannedTensor>,
    /// The part files.
    pub parts: Vec<PartPlan>,
    /// Sizes per group, class and format over all weights of the checkpoint.
    pub sizes: Vec<ClassSize>,
}

fn overflow() -> Error {
    Error::Codec("cache layout overflows 64 bits".to_string())
}

impl PackPlan {
    /// Plans the cache of `recipe` for a checkpoint. Reads no weight data.
    pub fn new(
        checkpoint: &MistralCheckpoint,
        recipe: &Recipe,
        key: CacheKey,
        max_part_bytes: u64,
    ) -> Result<Self> {
        recipe.validate()?;
        let catalog = checkpoint.catalog();
        let mut tensors = Vec::new();
        let mut sizes: Vec<ClassSize> = Vec::new();
        for stored in catalog.iter() {
            let name = stored.name();
            let (class, group) = match classify(name) {
                Some((_, TensorKind::Mxfp4Scale | TensorKind::Fp8Scale)) => continue,
                Some((key, TensorKind::Weight)) => (
                    TensorClass::of(&key, checkpoint.plan()),
                    Group::of(&key, checkpoint.plan()),
                ),
                None => (TensorClass::Other, Group::Unknown),
            };
            let weight = checkpoint.weight_by_name(name)?;
            let has_fp8_scales = matches!(weight.format(), WeightFormat::Bf16Fp8Grid { .. });
            let format = recipe.format_for(&TensorTraits {
                name,
                class,
                has_fp8_scales,
            });
            let elements = weight.num_elements() as u64;
            let mxfp4_scales = match (weight.format(), weight.scales()) {
                (WeightFormat::Mxfp4, Some(scales)) => scales.raw().len(),
                _ => 0,
            };
            let source_bytes = (weight.raw().len() + mxfp4_scales) as u64;
            let mut recipe_bytes = source_bytes;
            if format != PackFormat::Keep {
                let reject = |why: String| {
                    Error::Recipe(format!(
                        "`{name}` cannot be packed as {format} by recipe `{}`: {why}",
                        recipe.name
                    ))
                };
                match weight.format() {
                    WeightFormat::Bf16 | WeightFormat::F32 | WeightFormat::F16 => {
                        if format == PackFormat::Fp8E4m3 {
                            return Err(reject(
                                "the checkpoint has no FP8 block scales for it".to_string(),
                            ));
                        }
                    }
                    WeightFormat::Bf16Fp8Grid { block } => {
                        if format == PackFormat::Fp8E4m3 && block != BLOCK {
                            return Err(reject(format!(
                                "its FP8 scales cover {block} elements, the format needs {BLOCK}"
                            )));
                        }
                    }
                    other => {
                        return Err(reject(format!(
                            "source format {} is never repacked",
                            other.label()
                        )));
                    }
                }
                let layout = Layout::new(format, weight.shape())?;
                recipe_bytes = layout.packed_len();
                tensors.push(PlannedTensor {
                    name: name.to_string(),
                    class,
                    group,
                    format,
                    shape: weight.shape().to_vec(),
                    layout,
                    elements,
                    source_bytes,
                    part: 0,
                    code_offset: 0,
                    scale_offset: 0,
                });
            }
            let position = sizes
                .iter()
                .position(|s| s.group == group && s.class == class && s.format == format);
            let index = position.unwrap_or_else(|| {
                sizes.push(ClassSize {
                    group,
                    class,
                    format,
                    tensors: 0,
                    elements: 0,
                    source_bytes: 0,
                    recipe_bytes: 0,
                });
                sizes.len() - 1
            });
            sizes[index].tensors += 1;
            sizes[index].elements += elements;
            sizes[index].source_bytes += source_bytes;
            sizes[index].recipe_bytes += recipe_bytes;
        }
        sizes.sort_by_key(|s| (s.group, s.class, s.format));
        tensors.sort_by(|a, b| a.name.cmp(&b.name));

        let mut plan = PackPlan {
            key,
            recipe: recipe.clone(),
            tensors,
            parts: Vec::new(),
            sizes,
        };
        plan.assign_parts(max_part_bytes)?;
        Ok(plan)
    }

    fn entry(&self, tensor: &PlannedTensor, packed: Option<&PackedInfo>) -> TensorEntry {
        // The exponent offset of the integer formats is known only after the weights are
        // read. The plan reserves room for its widest text; the written header is padded.
        let widest = match tensor.format.int_bits() {
            Some(_) => *SCALE_EXP_RANGE.start(),
            None => 0,
        };
        let (sha256, scale_exp) = match packed {
            Some(info) => (info.sha256, info.scale_exp),
            None => (Digest::default(), widest),
        };
        TensorEntry {
            name: tensor.name.clone(),
            format: tensor.format,
            shape: tensor.shape.clone(),
            code_offset: tensor.code_offset,
            code_length: tensor.layout.code_len() as u64,
            code_row_stride: tensor.layout.code_row_stride as u64,
            scale_offset: tensor.scale_offset,
            scale_length: tensor.layout.scale_len() as u64,
            scale_row_stride: tensor.layout.scale_row_stride as u64,
            scale_exp,
            sha256,
        }
    }

    /// The header of a part. `packed` holds checksum and scale exponent per tensor of the
    /// part. Missing ones are a zero checksum and the widest exponent, which gives the header
    /// its planned length; the header that is written is padded with spaces to that length.
    pub fn header(&self, part: usize, part_count: usize, packed: &[PackedInfo]) -> Header {
        let range = self
            .parts
            .get(part)
            .map_or(0..0, |p| p.first..p.first + p.count);
        let tensors = self.tensors[range]
            .iter()
            .enumerate()
            .map(|(i, t)| self.entry(t, packed.get(i)))
            .collect();
        Header {
            key_id: self.key.id(),
            key: self.key.clone(),
            recipe: self.recipe.clone(),
            part_index: part as u32,
            part_count: part_count as u32,
            tensors,
        }
    }

    fn json_len<T: Serialize>(value: &T) -> Result<u64> {
        serde_json::to_vec(value)
            .map(|json| json.len() as u64)
            .map_err(|e| Error::Codec(format!("cannot serialise the cache header: {e}")))
    }

    /// Distributes the tensors over parts of at most `max_part_bytes` and fixes all offsets.
    fn assign_parts(&mut self, max_part_bytes: u64) -> Result<()> {
        // Upper bounds for the header: the fixed part with generous room for the part numbers,
        // and per tensor its entry with the longest possible offsets.
        let fixed_bound = Self::json_len(&self.header(usize::MAX, usize::MAX, &[]))? + 64;
        let mut parts: Vec<PartPlan> = Vec::new();
        let mut current = PartPlan {
            first: 0,
            count: 0,
            header_len: fixed_bound,
            data_offset: 0,
            data_len: 0,
            file_len: 0,
        };
        for index in 0..self.tensors.len() {
            let mut widest = self.entry(&self.tensors[index], None);
            widest.code_offset = u64::MAX;
            widest.scale_offset = u64::MAX;
            let entry_bound = Self::json_len(&widest)? + 1;
            let layout = self.tensors[index].layout;
            let place = |start: u64| -> Result<(u64, u64, u64)> {
                let code_offset = align_data(start).ok_or_else(overflow)?;
                let code_end = code_offset
                    .checked_add(layout.code_len() as u64)
                    .ok_or_else(overflow)?;
                let scale_offset = align_data(code_end).ok_or_else(overflow)?;
                let end = scale_offset
                    .checked_add(layout.scale_len() as u64)
                    .and_then(align_data)
                    .ok_or_else(overflow)?;
                Ok((code_offset, scale_offset, end))
            };
            let fits = |header_bound: u64, data_len: u64| -> bool {
                (PREAMBLE_LEN as u64)
                    .checked_add(header_bound)
                    .and_then(align_data)
                    .and_then(|data_offset| data_offset.checked_add(data_len))
                    .is_some_and(|file_len| file_len <= max_part_bytes)
            };
            let (mut code_offset, mut scale_offset, mut end) = place(current.data_len)?;
            if !fits(current.header_len + entry_bound, end) {
                if current.count > 0 {
                    parts.push(current);
                    current = PartPlan {
                        first: index,
                        count: 0,
                        header_len: fixed_bound,
                        data_offset: 0,
                        data_len: 0,
                        file_len: 0,
                    };
                    (code_offset, scale_offset, end) = place(0)?;
                }
                if !fits(current.header_len + entry_bound, end) {
                    return Err(Error::Recipe(format!(
                        "`{}` needs {end} bytes as {} and does not fit a part of {max_part_bytes} \
                         bytes",
                        self.tensors[index].name, self.tensors[index].format
                    )));
                }
            }
            let tensor = &mut self.tensors[index];
            tensor.part = parts.len();
            tensor.code_offset = code_offset;
            tensor.scale_offset = scale_offset;
            current.count += 1;
            current.header_len += entry_bound;
            current.data_len = end;
        }
        // A cache without tensors still has one (empty) part.
        parts.push(current);
        self.parts = parts;

        // Now the exact header lengths and file geometry.
        let count = self.parts.len();
        for part in 0..count {
            let header_len = Self::json_len(&self.header(part, count, &[]))?;
            let plan = &mut self.parts[part];
            if header_len > plan.header_len {
                return Err(Error::Codec(
                    "internal error: cache header exceeds its bound".to_string(),
                ));
            }
            plan.header_len = header_len;
            plan.data_offset = align_data(PREAMBLE_LEN as u64 + header_len).ok_or_else(overflow)?;
            plan.file_len = plan.data_offset + plan.data_len;
        }
        Ok(())
    }

    /// Size of all part files together.
    pub fn file_bytes(&self) -> u64 {
        self.parts.iter().map(|p| p.file_len).sum()
    }

    /// Sum of the packed planes of all tensors (without alignment and headers).
    pub fn packed_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.layout.packed_len()).sum()
    }

    /// Sum of the source bytes of the tensors that get packed.
    pub fn source_bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.source_bytes).sum()
    }

    /// File names of the parts.
    pub fn file_names(&self) -> Vec<String> {
        let id = self.key.id();
        (0..self.parts.len())
            .map(|part| cache_file_name(&self.recipe.name, &id, part))
            .collect()
    }
}

/// What is known about a tensor only after it was packed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PackedInfo {
    /// Checksum of both planes.
    pub sha256: Digest,
    /// Exponent offset of the block scales (0 unless the format is an integer format).
    pub scale_exp: i32,
}

/// What [`pack_checkpoint`] produced.
#[derive(Clone, Debug)]
pub struct PackOutcome {
    /// Key of the cache.
    pub key: CacheKey,
    /// The part files, in order.
    pub files: Vec<PathBuf>,
    /// Sizes, speed and error measures.
    pub report: RecipeReport,
}

/// What all chunks of one tensor have in common.
#[derive(Clone, Copy)]
struct ChunkJob<'a, 'w> {
    weight: &'a WeightView<'w>,
    layout: &'a Layout,
    /// The tensor is decoded in one piece (it is not a matrix).
    whole: bool,
    search: ScaleSearch,
    measure: bool,
}

/// The values of one chunk of rows.
struct ChunkValues {
    /// As stored in the checkpoint.
    stored: Vec<f32>,
    /// The FP8 rounding of `stored`, if the tensor has block scales and the target format is
    /// not the vendor grid itself.
    normative: Option<Vec<f32>>,
    /// The FP8 block scales of the checkpoint, if any.
    grid: Option<Vec<f32>>,
}

impl ChunkValues {
    /// What the lossy formats approximate.
    fn target(&self) -> &[f32] {
        self.normative.as_deref().unwrap_or(&self.stored)
    }
}

/// Reads `rows` rows starting at `first_row`.
fn load_chunk(job: &ChunkJob<'_, '_>, first_row: usize, rows: usize) -> Result<ChunkValues> {
    let ChunkJob {
        weight,
        layout,
        whole,
        ..
    } = *job;
    let mut stored = vec![0f32; rows * layout.cols];
    if whole {
        weight.decode_f32_into(&mut stored)?;
    } else {
        weight.decode_rows_into(first_row, rows, &mut stored)?;
    }

    // Tensors with FP8 block scales: the normative weight is the FP8 rounding of the stored one.
    let mut grid: Option<(Vec<f32>, usize)> = None;
    if let Some(view) = weight.scales().filter(|s| s.kind() == ScaleKind::F32) {
        let per_row = layout.cols / view.block();
        let raw = view.raw();
        let range = first_row * per_row * 4..(first_row + rows) * per_row * 4;
        let raw = raw.get(range).ok_or_else(|| {
            Error::Codec(format!("FP8 scales of `{}` are too short", weight.name()))
        })?;
        let values = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        grid = Some((values, view.block()));
    }
    let normative: Option<Vec<f32>> = match &grid {
        Some((grid, block)) if layout.format != PackFormat::Fp8E4m3 => {
            let mut effective = vec![0f32; stored.len()];
            fp8::round_blocks(&stored, grid, *block, &mut effective)?;
            Some(effective)
        }
        _ => None,
    };
    Ok(ChunkValues {
        stored,
        normative,
        grid: grid.map(|(grid, _)| grid),
    })
}

/// Packs one chunk of rows and returns its error measures `(vs_stored, vs_normative)`.
fn pack_chunk(
    job: &ChunkJob<'_, '_>,
    first_row: usize,
    codes: &mut [u8],
    scales: &mut [u8],
) -> Result<(ErrorStats, ErrorStats)> {
    let ChunkJob {
        layout,
        search,
        measure,
        ..
    } = *job;
    let rows = codes.len() / layout.code_row_stride;
    let values = load_chunk(job, first_row, rows)?;
    let (stored, target) = (&values.stored, values.target());
    codec::encode_rows(
        layout,
        target,
        values.grid.as_deref(),
        search,
        codes,
        scales,
    )?;

    let mut stats = (ErrorStats::default(), ErrorStats::default());
    if measure {
        let mut decoded = vec![0f32; stored.len()];
        codec::decode_rows(layout, codes, scales, &mut decoded)?;
        stats.0.accumulate(stored, &decoded);
        if layout.format == PackFormat::Fp8E4m3 {
            // The vendor grid is the normative weight itself.
            stats.1.accumulate(&decoded, &decoded);
        } else {
            stats.1.accumulate(target, &decoded);
        }
    }
    Ok(stats)
}

impl PlannedTensor {
    /// The report without error measures.
    fn report(&self) -> TensorReport {
        TensorReport {
            name: self.name.clone(),
            class: self.class,
            group: self.group,
            format: self.format,
            shape: self.shape.clone(),
            elements: self.elements,
            source_bytes: self.source_bytes,
            packed_bytes: self.layout.packed_len(),
            vs_stored: ErrorStats::default(),
            vs_normative: ErrorStats::default(),
        }
    }
}

/// Packs one tensor into freshly allocated planes. Also returns the layout with the exponent
/// offset that was chosen for the tensor.
fn pack_tensor(
    weight: &WeightView<'_>,
    planned: &PlannedTensor,
    search: ScaleSearch,
    options: &PackOptions,
) -> Result<(Vec<u8>, Vec<u8>, Layout, TensorReport)> {
    let (codes, scales, layout, totals) = pack_planes(weight, planned.layout, search, options)?;
    let report = TensorReport {
        vs_stored: totals.0,
        vs_normative: totals.1,
        ..planned.report()
    };
    Ok((codes, scales, layout, report))
}

/// The format `recipe` assigns to a weight tensor of `checkpoint`, exactly as [`PackPlan`]
/// decides it (class from the tensor name and the layer plan, FP8 scales from the catalog).
pub fn recipe_format(
    checkpoint: &MistralCheckpoint,
    recipe: &Recipe,
    weight: &WeightView<'_>,
) -> PackFormat {
    let class = match classify(weight.name()) {
        Some((key, _)) => TensorClass::of(&key, checkpoint.plan()),
        None => TensorClass::Other,
    };
    recipe.format_for(&TensorTraits {
        name: weight.name(),
        class,
        has_fp8_scales: matches!(weight.format(), WeightFormat::Bf16Fp8Grid { .. }),
    })
}

/// The weights an engine computes with when a tensor of the checkpoint is held in `format`:
/// the tensor is packed in memory exactly as [`pack_checkpoint`] packs it and decoded again.
///
/// [`PackFormat::Keep`] gives the normative weights: the stored values, rounded to the vendor's
/// FP8 grid if the tensor ships with block scales. The result equals
/// [`crate::cache::PackedTensor::decode_f32`] of a cache built with the same format and scale
/// search, value for value. A reference implementation uses this to compute with the weights
/// of a recipe without writing a cache.
pub fn effective_weights(
    weight: &WeightView<'_>,
    format: PackFormat,
    search: ScaleSearch,
) -> Result<Vec<f32>> {
    if format == PackFormat::Keep {
        let mut values = weight.decode_f32()?;
        if let WeightFormat::Bf16Fp8Grid { block } = weight.format()
            && let Some(scales) = weight.scales()
        {
            let scales = scales.decode_f32();
            let codes = fp8::encode_blocks(&values, &scales, block)?;
            fp8::decode_blocks(&codes, &scales, block, &mut values)?;
        }
        return Ok(values);
    }
    let reject = |why: &str| {
        Error::Recipe(format!(
            "`{}` cannot be packed as {format}: {why}",
            weight.name()
        ))
    };
    match weight.format() {
        WeightFormat::Bf16 | WeightFormat::F32 | WeightFormat::F16 => {
            if format == PackFormat::Fp8E4m3 {
                return Err(reject("the checkpoint has no FP8 block scales for it"));
            }
        }
        WeightFormat::Bf16Fp8Grid { block } => {
            if format == PackFormat::Fp8E4m3 && block != BLOCK {
                return Err(reject("its FP8 scales do not cover 32 elements"));
            }
        }
        _ => return Err(reject("its source format is never repacked")),
    }
    let layout = Layout::new(format, weight.shape())?;
    let options = PackOptions {
        measure: false,
        ..PackOptions::default()
    };
    let (codes, scales, layout, _) = pack_planes(weight, layout, search, &options)?;
    codec::decode_tensor(&layout, &codes, &scales)
}

/// Packs one tensor of the checkpoint into `format` in memory, exactly as [`pack_checkpoint`]
/// packs it: the code plane, the scale plane and the final layout (with the exponent offset of
/// the integer formats). An engine that lays the planes out its own way (for example codes and
/// scales of a row together) uses this instead of a cache file; the decoded values equal
/// [`effective_weights`] value for value. Fails for [`PackFormat::Keep`] and for the formats a
/// tensor cannot take (see [`effective_weights`]).
pub fn pack_tensor_planes(
    weight: &WeightView<'_>,
    format: PackFormat,
    search: ScaleSearch,
) -> Result<(Vec<u8>, Vec<u8>, Layout)> {
    let reject = |why: &str| {
        Error::Recipe(format!(
            "`{}` cannot be packed as {format}: {why}",
            weight.name()
        ))
    };
    match weight.format() {
        WeightFormat::Bf16 | WeightFormat::F32 | WeightFormat::F16 => {
            if format == PackFormat::Fp8E4m3 {
                return Err(reject("the checkpoint has no FP8 block scales for it"));
            }
        }
        WeightFormat::Bf16Fp8Grid { block } => {
            if format == PackFormat::Fp8E4m3 && block != BLOCK {
                return Err(reject("its FP8 scales do not cover 32 elements"));
            }
        }
        _ => return Err(reject("its source format is never repacked")),
    }
    let layout = Layout::new(format, weight.shape())?;
    let options = PackOptions {
        measure: false,
        ..PackOptions::default()
    };
    let (codes, scales, layout, _) = pack_planes(weight, layout, search, &options)?;
    Ok((codes, scales, layout))
}

/// Code plane, scale plane, final layout and the error measures `(vs_stored, vs_normative)`.
type PackedPlanes = (Vec<u8>, Vec<u8>, Layout, (ErrorStats, ErrorStats));

/// Packs one tensor into freshly allocated planes.
fn pack_planes(
    weight: &WeightView<'_>,
    mut layout: Layout,
    search: ScaleSearch,
    options: &PackOptions,
) -> Result<PackedPlanes> {
    let mut codes = vec![0u8; layout.code_len()];
    let mut scales = vec![0u8; layout.scale_len()];
    let mut totals = (ErrorStats::default(), ErrorStats::default());
    if layout.elements() > 0 {
        // Row-wise access exists for matrices; anything else is small and goes in one piece.
        let whole = weight.shape().len() != 2;
        let rows_per_chunk = if whole {
            layout.rows
        } else {
            (options.chunk_elements / layout.cols).clamp(1, layout.rows)
        };
        if layout.format.int_bits().is_some() {
            // First pass: the largest magnitude of the target fixes the exponent offset of
            // the block scales of the whole tensor.
            let job = ChunkJob {
                weight,
                layout: &layout,
                whole,
                search,
                measure: false,
            };
            let starts: Vec<usize> = (0..layout.rows).step_by(rows_per_chunk).collect();
            let maxima: Vec<f32> = starts
                .par_iter()
                .map(|&first| {
                    let rows = rows_per_chunk.min(layout.rows - first);
                    let values = load_chunk(&job, first, rows)?;
                    let finite = values.target().iter().filter(|v| v.is_finite());
                    Ok(finite.fold(0f32, |m, v| m.max(v.abs())))
                })
                .collect::<Result<_>>()?;
            let max_abs = maxima.iter().fold(0f32, |m, &v| m.max(v));
            layout = layout.with_scale_exp(scale_exp_for(layout.format, max_abs));
        }
        let job = ChunkJob {
            weight,
            layout: &layout,
            whole,
            search,
            measure: options.measure,
        };
        let chunks: Vec<(ErrorStats, ErrorStats)> = codes
            .par_chunks_mut(rows_per_chunk * layout.code_row_stride)
            .zip(scales.par_chunks_mut(rows_per_chunk * layout.scale_row_stride))
            .enumerate()
            .map(|(index, (codes, scales))| pack_chunk(&job, index * rows_per_chunk, codes, scales))
            .collect::<Result<_>>()?;
        // Merged in row order, so the sums do not depend on the thread schedule.
        for (vs_stored, vs_normative) in &chunks {
            totals.0.merge(vs_stored);
            totals.1.merge(vs_normative);
        }
    }
    Ok((codes, scales, layout, totals))
}

struct PartWriter<'a> {
    path: &'a Path,
    file: File,
    position: u64,
}

impl PartWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> Result<()> {
        self.file
            .write_all(bytes)
            .map_err(|e| Error::io(self.path, e))?;
        self.position += bytes.len() as u64;
        Ok(())
    }

    fn pad_to(&mut self, target: u64) -> Result<()> {
        const ZEROS: [u8; 4096] = [0; 4096];
        if target < self.position {
            return Err(Error::Codec(
                "internal error: cache writer moved backwards".to_string(),
            ));
        }
        while self.position < target {
            let len = (target - self.position).min(ZEROS.len() as u64) as usize;
            self.write(&ZEROS[..len])?;
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn write_part(
    checkpoint: &MistralCheckpoint,
    plan: &PackPlan,
    part: usize,
    path: &Path,
    options: &PackOptions,
    reports: &mut Vec<TensorReport>,
    planes: &PlanesFor<'_>,
    sources: &mut Vec<Digest>,
) -> Result<Digest> {
    let geometry = plan.parts[part];
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| Error::io(path, e))?;
    let mut writer = PartWriter {
        path,
        file,
        position: 0,
    };
    // Room for preamble and header; filled in at the end, when the checksums are known.
    writer.pad_to(geometry.data_offset)?;
    let mut digests = Vec::with_capacity(geometry.count);
    for planned in &plan.tensors[geometry.first..geometry.first + geometry.count] {
        let weight = checkpoint.weight_by_name(&planned.name)?;
        let ready = planes(&planned.name);
        sources.push(ready.map_or_else(|| sources::tensor_digest(&weight), |r| r.source));
        let ready = ready.map(|r| r.planes);
        if ready.is_some_and(|p| {
            p.layout.with_scale_exp(0) != planned.layout.with_scale_exp(0)
                || p.codes.len() != planned.layout.code_len()
                || p.scales.len() != planned.layout.scale_len()
        }) {
            return Err(Error::Codec(format!(
                "`{}`: packed in another layout than planned",
                planned.name
            )));
        }
        let made;
        let (codes, scales, layout, report) = match ready {
            Some(p) => (&p.codes, &p.scales, p.layout, planned.report()),
            None => {
                made = pack_tensor(&weight, planned, plan.recipe.scale_search, options)?;
                (&made.0, &made.1, made.2, made.3.clone())
            }
        };
        writer.pad_to(geometry.data_offset + planned.code_offset)?;
        writer.write(codes)?;
        writer.pad_to(geometry.data_offset + planned.scale_offset)?;
        writer.write(scales)?;
        digests.push(PackedInfo {
            sha256: plane_digest(codes, scales),
            scale_exp: layout.scale_exp,
        });
        reports.push(report);
    }
    writer.pad_to(geometry.file_len)?;

    let header = plan.header(part, plan.parts.len(), &digests);
    let json = header_json(&header, geometry.header_len as usize)?;
    if json.len() as u64 != geometry.header_len {
        return Err(Error::Codec(
            "internal error: cache header changed its length".to_string(),
        ));
    }
    let preamble = encode_preamble(&json, geometry.data_offset, geometry.file_len);
    let io = |e| Error::io(path, e);
    writer.file.seek(SeekFrom::Start(0)).map_err(io)?;
    writer.file.write_all(&preamble).map_err(io)?;
    writer.file.write_all(&json).map_err(io)?;
    writer.file.sync_all().map_err(io)?;
    Ok(Digest::of(&json))
}

/// Part of a temporary name that no other writer has.
pub(crate) fn nonce() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    // The time as well: in containers every program has the same process number.
    let since = SystemTime::now().duration_since(UNIX_EPOCH);
    format!(
        "{}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed),
        since.unwrap_or_default().as_nanos()
    )
}

/// Packs a checkpoint with a recipe and writes the cache into `out_dir`.
///
/// The parts are written under temporary names and renamed into place when all of them are
/// complete and synced, the first part last: a cache whose first part exists is complete. An
/// existing cache for the same key is replaced. Beside them goes the record of what was packed
/// ([`sources`]); if a weight file changes meanwhile, nothing is kept. On failure the temporary files are removed and
/// nothing else is touched.
pub fn pack_checkpoint(
    checkpoint: &MistralCheckpoint,
    recipe: &Recipe,
    out_dir: impl AsRef<Path>,
    options: &PackOptions,
) -> Result<PackOutcome> {
    pack_checkpoint_with(checkpoint, recipe, out_dir, options, &|_| None)
}

/// A tensor that is packed already, in the layout its format has in a cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Planes {
    /// Code plane.
    pub codes: Vec<u8>,
    /// Scale plane.
    pub scales: Vec<u8>,
    /// Layout with the exponent offset.
    pub layout: Layout,
}

/// [`Planes`] with what they were made from.
#[derive(Clone, Copy, Debug)]
pub struct Ready<'a> {
    /// The planes.
    pub planes: &'a Planes,
    /// [`sources::tensor_digest`] of the weight, taken when it was read for them.
    pub source: Digest,
}

/// The planes of a tensor by name, or `None` for the ones that are to be packed here.
pub type PlanesFor<'a> = dyn Fn(&str) -> Option<Ready<'a>> + 'a;

/// As [`pack_checkpoint`], with the tensors `planes` knows taken as they are. The error
/// measures of those stay empty.
pub fn pack_checkpoint_with(
    checkpoint: &MistralCheckpoint,
    recipe: &Recipe,
    out_dir: impl AsRef<Path>,
    options: &PackOptions,
    planes: &PlanesFor<'_>,
) -> Result<PackOutcome> {
    let out_dir = out_dir.as_ref();
    let key = CacheKey::for_checkpoint(checkpoint, recipe, options.fingerprint)?;
    let plan = PackPlan::new(checkpoint, recipe, key, options.max_part_bytes)?;
    fs::create_dir_all(out_dir).map_err(|e| Error::io(out_dir, e))?;

    let nonce = nonce();
    let mut names = plan.file_names();
    let parts = names.len();
    // Behind the parts, so it is there before the first of them.
    names.push(sources::name_beside(&names[0]));
    let mut finals: Vec<PathBuf> = names.iter().map(|name| out_dir.join(name)).collect();
    let temps: Vec<PathBuf> = names
        .iter()
        .map(|name| out_dir.join(format!(".{name}.tmp-{nonce}")))
        .collect();

    let started = Instant::now();
    let mut reports = Vec::with_capacity(plan.tensors.len());
    let mut packed = Vec::with_capacity(plan.tensors.len());
    let mut result = temps[..parts]
        .iter()
        .enumerate()
        .map(|(part, temp)| {
            write_part(
                checkpoint,
                &plan,
                part,
                temp,
                options,
                &mut reports,
                planes,
                &mut packed,
            )
        })
        .collect::<Result<Vec<Digest>>>()
        .and_then(|headers| sources::write_for(checkpoint, &temps[parts], &headers, &packed));
    if result.is_ok() {
        for (temp, target) in temps.iter().zip(&finals).rev() {
            result = fs::rename(temp, target).map_err(|e| Error::io(target, e));
            if result.is_err() {
                break;
            }
        }
    }
    if let Err(error) = result {
        for temp in &temps {
            // Best effort: the file may not exist or may already be renamed.
            let _ = fs::remove_file(temp);
        }
        return Err(error);
    }
    // Make the renames durable where the platform allows syncing a directory.
    if let Ok(dir) = File::open(out_dir) {
        let _ = dir.sync_all();
    }
    let seconds = started.elapsed().as_secs_f64();
    finals.truncate(parts);

    let report = RecipeReport {
        recipe: recipe.name.clone(),
        recipe_hash: plan.key.recipe_hash,
        key_id: plan.key.id(),
        measured: options.measure,
        source_bytes: plan.source_bytes(),
        packed_bytes: plan.packed_bytes(),
        file_bytes: plan.file_bytes(),
        seconds,
        tensors: reports,
    };
    Ok(PackOutcome {
        key: plan.key,
        files: finals,
        report,
    })
}
