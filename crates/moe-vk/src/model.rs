//! Loading a checkpoint into the arenas of the device.
//!
//! Every tensor is bound through `moe-core` (shapes and storage formats are
//! checked there), packed into the row-record scheme of the kernels and
//! uploaded so that the device, not the CPU, wrote or touched the pages
//! last ([`UploadMode::GpuCopy`] by default).
//!
//! * Routed experts stay packed MXFP4 as shipped; only the order changes
//!   (`w1` rows with their scales, `w2` column by column, see
//!   [`moe_twin::expert`]). The reordering runs on all cores, one layer of
//!   experts at a time.
//! * Dense matrices follow a [`Precision`]: in the tier `exact` a tensor
//!   with block scales is rounded to its FP8 grid and everything else stays
//!   bfloat16 as stored (the vendor's behaviour); in the tier `fast` a class
//!   of tensors can be stored as an integer format the kernel generator
//!   decodes. Only `exact` is checked against the golden values.
//!
//! Stacked matrices (one product instead of several): the six input
//! projections of a GDP mixer `[wq | wk | wv | wo_gate | w_decay | w_beta]`,
//! the attention projections `[wq; wk; wv]` and `[indexer.wk;
//! weights_proj]`, and the router with the latent down-projection `[gate;
//! down]` when both have the same format.

use std::path::Path;
use std::time::Instant;

use moe_core::desc::{AttnDesc, ModelDesc};
use moe_core::weights::{
    AttnWeights as CoreAttn, Connection, FfnWeights, MixerWeights, ModelWeights, MoeWeights,
};
use moe_format::readahead::{Gate, Inspect, READERS, read_ahead_inspected};
use moe_format::{MistralCheckpoint, WeightFormat as Stored, WeightView};

use self::expert_load::{ExpertPacker, as_bytes};
use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::attn::{AttnPlacement, AttnShape, MatRef, matrix_from_view};
use crate::device::{BufferId, Gpu};
use crate::error::{Error, Result};
use crate::ffn::FfnParams;
use crate::gdp::{GdpParams, GdpShape, neg_exp, stream_factors};
use crate::kernelgen::{ExpertShape, RowPlan, WeightFormat};
use crate::kernels::Kernels;
use crate::moe_block::{MoeMatrices, MoeParams, MoeShape};
use crate::pack::{PackedMatrix, ScaleData};
use crate::prefill::f16::resident;
use crate::prompt_weights;
use crate::trunk::MatrixRef;
use crate::trunk_run::TrunkPlans;

#[path = "expert_load.rs"]
mod expert_load;

/// Classes of dense tensors that can get their own storage format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TensorClass {
    /// The six input projections of a GDP mixer.
    GdpInput,
    /// The output projection of a GDP mixer.
    GdpOutput,
    /// Attention `wq`, `wk`, `wv`, `wo`.
    Attention,
    /// Indexer `wq_b`, `wk`, `weights_proj`.
    Indexer,
    /// Dense feed-forward `w1`, `w2`.
    DenseFfn,
    /// Router `gate`.
    Router,
    /// Latent `down` and `up` projections.
    Latent,
    /// Shared expert `w1`, `w2`.
    SharedExpert,
    /// Output head.
    Head,
    /// `mtp_linear`.
    MtpLinear,
}

/// Storage of a class of dense tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    /// The vendor's reading: FP8 grid where the checkpoint ships block
    /// scales, bfloat16 as stored otherwise.
    Exact,
    /// bfloat16 as stored, also where the checkpoint ships block scales
    /// (the second reading of the model specification).
    AsStored,
    /// Two's-complement integers of 4 to 8 bits with an `f32` scale per
    /// block of 32 (largest magnitude of the block maps to the largest code).
    Int(u8),
    /// The format a precision recipe of `moe-pack` assigns, packed exactly
    /// as `moe-pack` packs it (the same weights as its cache files and as
    /// the reference with that recipe); `Keep` and `Fp8E4m3` are the
    /// vendor's reading, the integer formats carry the 8-bit block scale
    /// ([`Scale::E4m4`](crate::kernelgen::Scale)), MXFP4 its exponent byte.
    Packed(moe_pack::PackFormat, moe_pack::ScaleSearch),
}

/// The storage of every class of dense tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Precision {
    /// Name of the tier (`exact`, `fast`).
    pub name: String,
    /// Per class; classes not listed are [`Storage::Exact`].
    pub classes: Vec<(TensorClass, Storage)>,
}

impl Precision {
    /// The tier `exact`: the vendor's reading for every tensor.
    pub fn exact() -> Precision {
        Precision {
            name: "exact".into(),
            classes: Vec::new(),
        }
    }

    /// Every dense tensor as stored (bfloat16), scales ignored.
    pub fn as_stored() -> Precision {
        use TensorClass::*;
        Precision {
            name: "bf16".into(),
            classes: [
                GdpInput,
                GdpOutput,
                Attention,
                Indexer,
                DenseFfn,
                Router,
                Latent,
                SharedExpert,
                Head,
                MtpLinear,
            ]
            .into_iter()
            .map(|c| (c, Storage::AsStored))
            .collect(),
        }
    }

    /// The tier `fast`, a first proposal with the formats the kernel
    /// generator decodes: GDP inputs 4 bit, head and attention and GDP
    /// output 6 bit, feed-forwards and latent projections 5 bit, router,
    /// indexer and `mtp_linear` 8 bit. Not checked against golden values.
    pub fn fast() -> Precision {
        use TensorClass::*;
        Precision {
            name: "fast".into(),
            classes: vec![
                (GdpInput, Storage::Int(4)),
                (GdpOutput, Storage::Int(6)),
                (Attention, Storage::Int(6)),
                (Indexer, Storage::Int(8)),
                (DenseFfn, Storage::Int(5)),
                (Router, Storage::Int(8)),
                (Latent, Storage::Int(5)),
                (SharedExpert, Storage::Int(5)),
                (Head, Storage::Int(6)),
                (MtpLinear, Storage::Int(8)),
            ],
        }
    }

    /// The storage of a class.
    pub fn of(&self, class: TensorClass) -> Storage {
        self.classes
            .iter()
            .find(|(c, _)| *c == class)
            .map_or(Storage::Exact, |(_, s)| *s)
    }
}

/// How a model is loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadOptions {
    /// Storage of the dense tensors.
    pub precision: Precision,
    /// How bytes reach the arena.
    pub upload: UploadMode,
    /// Threads for reordering the experts (0: all cores).
    pub threads: usize,
    /// Threads that read the weight files in order ahead of their use
    /// ([`moe_format::readahead`]). 0: every use reads through the mapping itself.
    pub readers: usize,
    /// Buffer size limit of the arena (`None`: the device limit).
    pub chunk_limit: Option<u64>,
    /// Largest number of bytes the process may hold on the device (weights
    /// plus [`LoadOptions::reserve_bytes`]); the load stops before
    /// allocating when the plan is larger.
    pub max_device_bytes: Option<u64>,
    /// Device bytes the caller needs besides the weights (state, stores,
    /// work buffers); part of the check before the load.
    pub reserve_bytes: u64,
    /// System memory that has to be left beside all of that: for the rest of the machine, and for
    /// what the process will take there itself.
    pub host_margin: u64,
    /// A precision recipe of `moe-pack`. When set, it decides the format of
    /// every dense tensor (and [`LoadOptions::precision`] only names the
    /// tier).
    pub recipe: Option<moe_pack::Recipe>,
    /// A directory of `moe-pack` cache files. With a recipe, the packed
    /// tensors come from the cache file of this checkpoint and recipe there
    /// (checked through its header: recipe hash, format and codec revision,
    /// fingerprints of `params.json` and the weight files) instead of being
    /// packed while loading; the bits are the same. Without a matching file
    /// the tensors are packed as without a cache.
    pub pack_cache: Option<std::path::PathBuf>,
    /// An opened cache of this checkpoint and recipe whose data was already compared with its
    /// checksums; in place of [`LoadOptions::pack_cache`]. The load reads what was checked, also
    /// if the file is replaced or removed meanwhile.
    pub pack: Option<std::sync::Arc<moe_pack::PackCache>>,
    /// Keep the router and the projection beside it two matrices also where they have one format.
    /// The order of a write pass with its two chains side by side knows them apart
    /// ([`crate::kernel_choice`], `decode_order`).
    pub router_apart: bool,
    /// With [`LoadOptions::pack_cache`]: if no matching cache file is there,
    /// pack the checkpoint into one first (and load from it).
    pub write_pack_cache: bool,
    /// Compare what is read of the weight files with their checksums, kept in this directory
    /// ([`moe_pack::check`]). Takes readers, also where [`LoadOptions::readers`] is 0.
    pub check_weights: Option<std::path::PathBuf>,
    /// Layout of the expert records ([`moe_twin::variant2::Layout`]; the
    /// standard one by default). Other layouts are permutations of the
    /// standard record's words: the up part in tiles of 64 rows (`T64`), the
    /// down part with the scales of every block of 32 columns next to their
    /// codes in groups of columns (`Grouped`). The numbering of the inner
    /// units, and with it the zero-column mask, does not change. Only the
    /// expert kernels made for a layout can read it.
    pub expert_layout: moe_twin::variant2::Layout,
    /// Make the FP16 copies of the dense weights for prompts from the checkpoint while it is read
    /// ([`crate::prompt_weights`]): `Some(true)` with the copies of `prefill.dense_blocks` in
    /// blocks, `Some(false)` with all in strips. `None`: no copies here.
    pub prompt_copies: Option<bool>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            precision: Precision::exact(),
            upload: UploadMode::GpuCopy,
            threads: 0,
            readers: 0,
            chunk_limit: None,
            max_device_bytes: None,
            reserve_bytes: 0,
            host_margin: crate::headroom::HOST_MARGIN,
            recipe: None,
            pack_cache: None,
            pack: None,
            router_apart: false,
            write_pack_cache: false,
            check_weights: None,
            expert_layout: moe_twin::variant2::Layout::STD,
            prompt_copies: None,
        }
    }
}

/// Stream factors and norm gain of a connection.
#[derive(Debug, Clone, PartialEq)]
pub struct ConnParams {
    /// `sigmoid(read_logit)` per stream.
    pub read: Vec<f32>,
    /// `2 sigmoid(write_logit)` per stream.
    pub write: Vec<f32>,
    /// `1 - max_forget sigmoid(-retention_logit)` per stream.
    pub keep: Vec<f32>,
    /// Gain of the norm of the read.
    pub gain: Vec<f32>,
}

/// The mixer of a block on the device.
#[derive(Debug, Clone, PartialEq)]
pub enum DeviceMixer {
    /// GDP mixer: stacked input projections, output projection, small tensors.
    Gdp {
        /// Stacked input projections.
        proj: MatrixRef,
        /// `wo`.
        wo: MatrixRef,
        /// Small tensors.
        params: GdpParams,
    },
    /// Sparse attention.
    Attention {
        /// The matrices.
        at: AttnPlacement,
        /// Indexer norms (`q_input_norm` gain and bias, `k_norm` gain and bias).
        norms: Vec<f32>,
        /// The connection of the mixer.
        conn: ConnParams,
    },
}

/// The feed-forward of a block on the device.
// A model holds a few dozen of these; boxing would only add an indirection.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum DeviceFfn {
    /// Dense feed-forward.
    Dense {
        /// `w1`.
        w1: MatrixRef,
        /// `w2`.
        w2: MatrixRef,
        /// Small tensors.
        params: FfnParams,
    },
    /// Mixture of experts.
    Moe {
        /// The matrices and the expert records.
        mats: MoeMatrices,
        /// Small tensors.
        params: MoeParams,
    },
}

/// One block on the device.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceBlock {
    /// Pattern position of the mixer.
    pub mixer_position: usize,
    /// The mixer.
    pub mixer: DeviceMixer,
    /// Pattern position and tensors of the feed-forward.
    pub ffn: Option<(usize, DeviceFfn)>,
}

/// The MTP block on the device.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceMtp {
    /// Where its weights are.
    pub at: crate::mtp::MtpPlacement,
    /// Gains: `norm_e`, `norm_h`, `attention_norm`, shortcut norm,
    /// `ffn_norm`, latent norm, `mtp_norm`.
    pub gains: Vec<f32>,
    /// Router biases.
    pub router_bias: Vec<f32>,
    /// Indexer norms of its attention.
    pub attn_norms: Vec<f32>,
}

/// Time and bytes of a load.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LoadReport {
    /// Whole load in seconds.
    pub seconds: f64,
    /// Seconds spent reordering experts (wall clock, all threads).
    /// The next batch is written while the last one is uploaded, so this overlaps the upload.
    pub expert_reorder_seconds: f64,
    /// Seconds the upload waited for the next experts, their reading included.
    pub expert_wait_seconds: f64,
    /// Seconds the load waited for the readers of the weight files
    /// ([`moe_format::readahead`]); not part of the reordering.
    pub read_wait_seconds: f64,
    /// Bytes the readers read; the rest was in the page cache.
    pub read_bytes: u64,
    /// What the check of the weight files found ([`LoadOptions::check_weights`]).
    pub checked: Option<moe_pack::check::Checked>,
    /// Kernels the driver translated during the load.
    pub kernels_ahead: crate::ahead::AheadReport,
    /// Experts reordered.
    pub experts: u64,
    /// Seconds spent uploading.
    pub upload_seconds: f64,
    /// Bytes uploaded: dense matrices, experts, embedding.
    pub dense_bytes: u64,
    /// Bytes of expert records.
    pub expert_bytes: u64,
    /// Bytes of the embedding table.
    pub embedding_bytes: u64,
    /// Arena buffers.
    pub arena_buffers: usize,
    /// Bytes uploaded straight from the mapping of the files.
    pub streamed_bytes: u64,
    /// The first part of the `moe-pack` cache the packed tensors came from.
    pub pack_cache: Option<std::path::PathBuf>,
    /// The cache was written by this load ([`LoadOptions::write_pack_cache`]).
    pub pack_cache_written: bool,
    /// Seconds spent finding (and writing) the cache.
    pub pack_cache_seconds: f64,
    /// Tensors taken from the cache.
    pub pack_cache_tensors: u64,
    /// Bytes of the copies for prompts made from the checkpoint ([`LoadOptions::prompt_copies`]).
    pub prompt_copy_bytes: u64,
    /// Seconds for them: converting alone, and with the upload.
    pub prompt_convert_seconds: f64,
    pub prompt_copy_seconds: f64,
}

/// A model in the arena of a device.
#[derive(Debug)]
pub struct DeviceModel {
    /// The model description.
    pub desc: ModelDesc,
    /// The arena with every matrix.
    pub arena: Arena,
    /// The precision it was loaded with.
    pub precision: Precision,
    /// The embedding table (bfloat16).
    pub embedding: MatRef,
    /// The output matrix.
    pub output: MatRef,
    /// Final read: factors per stream and gain.
    pub readout: (Vec<f32>, Vec<f32>),
    /// The blocks.
    pub blocks: Vec<DeviceBlock>,
    /// The MTP block.
    pub mtp: Option<DeviceMtp>,
    /// Shape of the GDP mixers.
    pub gdp: GdpShape,
    /// Shape of the mixture-of-experts sublayers.
    pub moe: MoeShape,
    /// Plans of the trunk products.
    pub plans: TrunkPlans,
    /// What the load did.
    pub report: LoadReport,
    /// The memory plan the load was checked against.
    pub memory: MemoryPlan,
    /// Layout of the expert records ([`LoadOptions::expert_layout`]).
    pub expert_layout: moe_twin::variant2::Layout,
    /// Vectors of pictures that stand for rows of the embedding table; `None`: the model takes
    /// no pictures, and the kernels know nothing of them.
    pub pictures: Option<crate::pictures::Held>,
    /// The copies for prompts ([`LoadOptions::prompt_copies`]) until the backend takes them.
    pub(crate) prompt_copies: Option<resident::Cache>,
}

fn floats(view: &WeightView<'_>) -> Result<Vec<f32>> {
    view.decode_f32()
        .map_err(|e| Error::Range(format!("`{}`: {e}", view.name())))
}

fn conn(c: &Connection<'_>, max_forget: f32) -> Result<ConnParams> {
    let (read, write, keep) = stream_factors(
        &floats(&c.read_logit)?,
        &floats(&c.write_logit)?,
        &floats(&c.retention_logit)?,
        max_forget,
    );
    Ok(ConnParams {
        read,
        write,
        keep,
        gain: floats(&c.norm)?,
    })
}

/// Packs `values` (row-major) as integers of `bits` bits with one `f32`
/// scale per block of 32: `scale = max|v| / (2^(bits-1) - 1)`, codes
/// rounded to nearest.
pub fn pack_int(rows: u32, cols: u32, values: &[f32], bits: u8) -> Result<PackedMatrix> {
    if !(4..=8).contains(&bits) || !cols.is_multiple_of(32) {
        return Err(Error::Range(format!(
            "integer storage of {bits} bits for {cols} columns"
        )));
    }
    let qmax = ((1i32 << (bits - 1)) - 1) as f32;
    let mask = (1u32 << bits) - 1;
    let mut codes = Vec::with_capacity(values.len());
    let mut scales = Vec::with_capacity(values.len() / 32);
    for block in values.chunks(32) {
        let peak = block.iter().fold(0f32, |m, v| m.max(v.abs()));
        let scale = if peak > 0.0 && peak.is_finite() {
            peak / qmax
        } else {
            1.0
        };
        scales.push(scale);
        for v in block {
            let q = (v / scale).round().clamp(-qmax, qmax) as i32;
            codes.push((q as u32 & mask) as u16);
        }
    }
    Ok(PackedMatrix::pack(
        WeightFormat::int(bits),
        rows,
        cols,
        &codes,
        &ScaleData::F32(scales),
    )?)
}

/// Packs one matrix of the checkpoint in the storage of its class.
pub fn pack_view(view: &WeightView<'_>, storage: Storage) -> Result<PackedMatrix> {
    let [rows, cols] = view.shape() else {
        return Err(Error::Range(format!("`{}` is not a matrix", view.name())));
    };
    let (rows, cols) = (*rows as u32, *cols as u32);
    match storage {
        Storage::Exact => {
            if view.scales().is_none() && view.format() == Stored::Bf16 && cols.is_multiple_of(32) {
                // bfloat16 as stored: the row records are the raw bytes.
                let raw = view.raw();
                let (words, rest) = raw.as_chunks::<4>();
                if !rest.is_empty() || words.len() != (rows * cols / 2) as usize {
                    return Err(Error::Range(format!("`{}`: size", view.name())));
                }
                return Ok(PackedMatrix {
                    format: WeightFormat::BF16,
                    rows,
                    cols,
                    words: words.iter().map(|b| u32::from_le_bytes(*b)).collect(),
                });
            }
            matrix_from_view(view, false)
        }
        Storage::AsStored => matrix_from_view(view, true),
        Storage::Packed(f, search) => pack_recipe(view, f, search),
        Storage::Int(bits) => {
            // The target is the normative weight: on the FP8 grid where the
            // checkpoint ships scales.
            let exact = matrix_from_view(view, false)?;
            let mut values = vec![0f32; (rows * cols) as usize];
            for r in 0..rows as usize {
                for c in 0..cols as usize {
                    values[r * cols as usize + c] = exact.element(r, c) * exact.scale(r, c / 32);
                }
            }
            pack_int(rows, cols, &values, bits)
        }
    }
}

/// Attention shape of a layer.
pub fn attn_shape(desc: &ModelDesc, a: &AttnDesc) -> AttnShape {
    AttnShape {
        dim: desc.dim as u32,
        heads: a.heads as u32,
        head_dim: a.head_dim as u32,
        idx_heads: a.indexer_heads as u32,
        idx_dim: a.indexer_dim as u32,
        topk: a.topk as u32,
        idx_eps: a.indexer_eps,
    }
}

/// Groups of weights in the memory plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WeightGroup {
    /// The embedding table.
    Embedding,
    /// The output matrix.
    Head,
    /// Dense matrices of the trunk (mixers, feed-forwards, router, latent
    /// projections, shared experts).
    Trunk,
    /// Routed experts of the trunk.
    Experts,
    /// Dense matrices of the MTP block.
    MtpDense,
    /// Routed experts of the MTP block.
    MtpExperts,
}

impl WeightGroup {
    /// Every group in report order.
    pub const ALL: [WeightGroup; 6] = [
        WeightGroup::Embedding,
        WeightGroup::Head,
        WeightGroup::Trunk,
        WeightGroup::Experts,
        WeightGroup::MtpDense,
        WeightGroup::MtpExperts,
    ];

    /// Name in reports.
    pub fn name(self) -> &'static str {
        match self {
            WeightGroup::Embedding => "embedding",
            WeightGroup::Head => "head",
            WeightGroup::Trunk => "trunk",
            WeightGroup::Experts => "experts",
            WeightGroup::MtpDense => "mtp_dense",
            WeightGroup::MtpExperts => "mtp_experts",
        }
    }
}

/// What a load will put on the device and how much host memory it needs,
/// computed from the tensor headers before anything is allocated or read.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MemoryPlan {
    /// Device bytes per weight group (with alignment inside the arena).
    pub groups: Vec<(WeightGroup, u64)>,
    /// Device bytes of all arena buffers.
    pub weight_bytes: u64,
    /// Number of arena buffers.
    pub buffers: usize,
    /// Largest arena buffer in bytes.
    pub largest_buffer: u64,
    /// Bytes read from the checkpoint files (the tensors the pass uses).
    pub file_bytes: u64,
    /// Peak of the host heap during the load (largest tensor packed in
    /// memory at once, conversion buffers, staging of the copies, what the
    /// readers hold). The files themselves are read through a mapping and
    /// are not copied to the heap.
    pub host_peak_bytes: u64,
    /// What the load has on the host heap at once in any case: the largest
    /// tensor in its packed form, or two batches of experts.
    pub host_least_bytes: u64,
    /// Tensors uploaded straight from the mapping (no conversion).
    pub streamed_tensors: usize,
    /// Tensors converted on the host (rounded, packed or reordered).
    pub converted_tensors: usize,
}

impl MemoryPlan {
    /// The plan as JSON (bytes and GiB).
    pub fn to_json(&self) -> serde_json::Value {
        let gib = |b: u64| (b as f64 / (1u64 << 30) as f64 * 1000.0).round() / 1000.0;
        let groups: serde_json::Map<String, serde_json::Value> = self
            .groups
            .iter()
            .map(|(g, b)| (g.name().to_string(), serde_json::json!(b)))
            .collect();
        serde_json::json!({
            "groups_bytes": groups,
            "weight_bytes": self.weight_bytes,
            "weight_gib": gib(self.weight_bytes),
            "buffers": self.buffers,
            "largest_buffer_bytes": self.largest_buffer,
            "file_bytes": self.file_bytes,
            "host_peak_bytes": self.host_peak_bytes,
            "host_peak_gib": gib(self.host_peak_bytes),
            "host_least_bytes": self.host_least_bytes,
            "streamed_tensors": self.streamed_tensors,
            "converted_tensors": self.converted_tensors,
        })
    }
}

/// Progress of a load, reported after every uploaded tensor or batch of
/// experts.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadProgress {
    /// Device bytes written so far.
    pub done_bytes: u64,
    /// Device bytes of the whole load.
    pub total_bytes: u64,
    /// Seconds since the upload started.
    pub seconds: f64,
    /// Name of the placement just written.
    pub name: String,
}

/// One matrix stacked into a placement, starting at `first_row`.
#[derive(Clone, Copy)]
struct Part<'w> {
    view: &'w WeightView<'w>,
    storage: Storage,
    first_row: u32,
}

/// What has to be uploaded into a placement.
enum Job<'w> {
    /// Dense matrices stacked on top of each other.
    Matrix {
        placement: usize,
        format: WeightFormat,
        parts: Vec<Part<'w>>,
    },
    /// The routed experts of one sublayer.
    Experts {
        placement: usize,
        moe: &'w MoeWeights<'w>,
    },
}

/// The storage format a matrix gets, from its header alone.
fn planned_format(view: &WeightView<'_>, storage: Storage) -> WeightFormat {
    use moe_pack::PackFormat as P;
    match storage {
        Storage::Exact | Storage::Packed(P::Keep | P::Fp8E4m3, _) if view.scales().is_some() => {
            WeightFormat::FP8
        }
        Storage::Exact | Storage::AsStored | Storage::Packed(P::Keep | P::Fp8E4m3, _) => {
            WeightFormat::BF16
        }
        Storage::Int(bits) => WeightFormat::int(bits),
        Storage::Packed(P::Mxfp4, _) => WeightFormat::MXFP4,
        Storage::Packed(f, _) => WeightFormat::int_e4m4(f.int_bits().unwrap_or(8) as u8),
    }
}

/// Packs a matrix as `moe-pack` packs it into `format` and lays the planes
/// out as row records: the codes of a row, then (integer formats) the
/// biased exponent of the tensor and the scale bytes, or (MXFP4) the
/// exponent bytes. `Keep` and `Fp8E4m3` are the vendor's reading.
pub fn pack_recipe(
    view: &WeightView<'_>,
    format: moe_pack::PackFormat,
    search: moe_pack::ScaleSearch,
) -> Result<PackedMatrix> {
    use moe_pack::PackFormat as P;
    let [rows, cols] = view.shape() else {
        return Err(Error::Range(format!("`{}` is not a matrix", view.name())));
    };
    let (rows, cols) = (*rows, *cols);
    if matches!(format, P::Keep | P::Fp8E4m3) {
        return pack_view(view, Storage::Exact);
    }
    if !cols.is_multiple_of(32) {
        return Err(Error::Range(format!(
            "`{}`: {cols} columns are not a multiple of 32",
            view.name()
        )));
    }
    pack_recipe_with(view, format, search, rows, cols)
}

fn pack_recipe_with(
    view: &WeightView<'_>,
    format: moe_pack::PackFormat,
    search: moe_pack::ScaleSearch,
    rows: usize,
    cols: usize,
) -> Result<PackedMatrix> {
    let (codes, scales, layout) = moe_pack::pack_tensor_planes(view, format, search)
        .map_err(|e| Error::Range(format!("`{}`: {e}", view.name())))?;
    matrix_from_planes(view, format, search, rows, cols, &codes, &scales, &layout)
}

/// The row records of a matrix of the device from the code and scale planes
/// of `moe-pack` (packed in memory or read from a cache file).
#[allow(clippy::too_many_arguments)]
fn matrix_from_planes(
    view: &WeightView<'_>,
    format: moe_pack::PackFormat,
    search: moe_pack::ScaleSearch,
    rows: usize,
    cols: usize,
    codes: &[u8],
    scales: &[u8],
    layout: &moe_pack::Layout,
) -> Result<PackedMatrix> {
    use moe_pack::PackFormat as P;
    let wf = planned_format(view, Storage::Packed(format, search));
    let nblk = cols / 32;
    let row_words = wf.row_words(cols as u32) as usize;
    let code_words = wf.code_words(cols as u32) as usize;
    if layout.code_row_bytes != code_words * 4
        || layout.rows != rows
        || codes.len() < (rows.max(1) - 1) * layout.code_row_stride + layout.code_row_bytes
        || scales.len() < (rows.max(1) - 1) * layout.scale_row_stride + nblk
    {
        return Err(Error::Check(format!(
            "`{}`: packed rows of {} bytes, the records hold {}",
            view.name(),
            layout.code_row_bytes,
            code_words * 4
        )));
    }
    let base = if format == P::Mxfp4 {
        None
    } else {
        Some(
            crate::pack::ScaleData::e4m4_base(layout.scale_exp).ok_or_else(|| {
                Error::Range(format!(
                    "`{}`: scale exponent {} gives scales outside the normal range of f32",
                    view.name(),
                    layout.scale_exp
                ))
            })?,
        )
    };
    let mut words = vec![0u32; rows * row_words];
    for r in 0..rows {
        let rec = &mut words[r * row_words..(r + 1) * row_words];
        let crow = &codes[r * layout.code_row_stride..][..layout.code_row_bytes];
        for (w, b) in rec[..code_words].iter_mut().zip(crow.as_chunks::<4>().0) {
            *w = u32::from_le_bytes(*b);
        }
        let srow = &scales[r * layout.scale_row_stride..][..nblk];
        let mut at = code_words;
        if let Some(b) = base {
            rec[at] = b;
            at += 1;
        }
        for (k, c) in srow.iter().enumerate() {
            rec[at + k / 4] |= u32::from(*c) << ((k % 4) * 8);
        }
    }
    Ok(PackedMatrix {
        format: wf,
        rows: rows as u32,
        cols: cols as u32,
        words,
    })
}

/// The row records of a matrix in the storage `storage` from a `moe-pack`
/// cache: `Some` if the storage is a packed format the cache holds for this
/// tensor (same format), with the same bits as [`pack_view`]; `None` if the
/// tensor has to be packed (or read) as without a cache.
pub fn pack_view_from_cache(
    view: &WeightView<'_>,
    storage: Storage,
    cache: &moe_pack::PackCache,
) -> Result<Option<PackedMatrix>> {
    use moe_pack::PackFormat as P;
    let Storage::Packed(format, search) = storage else {
        return Ok(None);
    };
    if matches!(format, P::Keep | P::Fp8E4m3) {
        return Ok(None);
    }
    let Some(t) = cache.tensor(view.name()) else {
        return Ok(None);
    };
    let [rows, cols] = view.shape() else {
        return Ok(None);
    };
    if t.format() != format || t.shape() != view.shape() || !cols.is_multiple_of(32) {
        return Ok(None);
    }
    matrix_from_planes(
        view,
        format,
        search,
        *rows,
        *cols,
        t.codes(),
        t.scales(),
        t.layout(),
    )
    .map(Some)
}

/// Opens the `moe-pack` cache of `recipe` for the checkpoint in `dir`, or
/// with `write` packs the checkpoint into one there first. `Ok(None)` if
/// there is none and none is to be written, or if it cannot be written; the
/// load then packs as without a cache. The cache is checked against
/// the checkpoint through the key in its file name and header (recipe hash,
/// format and codec revision, quick fingerprints of `params.json` and the
/// weight files), then against the weights it was made from
/// ([`moe_pack::PackCache::check_sources`]), and its data against the checksums in its header. With
/// `write` a damaged cache is packed anew, and other caches in `dir` give way
/// while all take more than [`moe_pack::tidy::KEEP_BYTES`].
pub fn open_pack_cache(
    checkpoint: &MistralCheckpoint,
    recipe: &moe_pack::Recipe,
    dir: &Path,
    write: bool,
) -> Result<Option<(moe_pack::PackCache, bool)>> {
    use moe_pack::{CacheError, Error as PackError, PackCache};
    let tidy = |cache: &PackCache| {
        for (file, _) in cache.tidy_others(moe_pack::tidy::KEEP_BYTES) {
            eprintln!("pack cache {}: removed, unused for longest", file.display());
        }
    };
    let foreign = |e: &PackError| {
        let PackError::Cache { kind, .. } = e else {
            return false;
        };
        matches!(kind, CacheError::KeyMismatch { .. })
    };
    let err = |e: PackError| Error::Range(format!("pack cache {}: {e}", dir.display()));
    let key =
        moe_pack::CacheKey::for_checkpoint(checkpoint, recipe, moe_pack::FingerprintMode::Quick)
            .map_err(err)?;
    let found = PackCache::find(dir, recipe, &key).and_then(|cache| {
        if let Some(cache) = &cache {
            cache.check_sources(checkpoint, &mut |why, bytes| {
                eprintln!(
                    "pack cache {}: {why}; reading {:.1} GB of the weight files to compare them",
                    dir.display(),
                    bytes as f64 / 1e9
                );
            })?;
            cache.read_and_verify()?;
        }
        Ok(cache)
    });
    match found {
        Ok(Some(cache)) => {
            if write {
                tidy(&cache);
            }
            return Ok(Some((cache, false)));
        }
        // Feedback needs the inputs of the matrices: whoever asks for it makes the file first.
        Ok(None) if recipe.scale_search == moe_pack::ScaleSearch::Feedback => {
            return Err(Error::Range(format!(
                "pack cache {}: the calibrated weights are not there",
                dir.display()
            )));
        }
        Ok(None) if !write => return Ok(None),
        Ok(None) => {}
        // The file of another checkpoint under this name is no damage: somebody put it there.
        Err(e)
            if !write || foreign(&e) || recipe.scale_search == moe_pack::ScaleSearch::Feedback =>
        {
            return Err(err(e));
        }
        Err(e) => eprintln!("pack cache {}: {e}; packed anew", dir.display()),
    }
    let options = moe_pack::PackOptions {
        measure: false,
        fingerprint: moe_pack::FingerprintMode::Quick,
        ..moe_pack::PackOptions::default()
    };
    match moe_pack::pack_checkpoint(checkpoint, recipe, dir, &options) {
        Ok(_) => {}
        Err(e @ PackError::Io { .. }) => {
            eprintln!("pack cache {}: {e}; loading without it", dir.display());
            return Ok(None);
        }
        Err(e) => return Err(err(e)),
    }
    let cache = PackCache::open(dir, recipe, &key).map_err(err)?;
    tidy(&cache);
    Ok(Some((cache, true)))
}

/// Whether the row records of a matrix are its stored bytes.
fn is_raw(view: &WeightView<'_>, format: WeightFormat) -> bool {
    format == WeightFormat::BF16
        && view.scales().is_none()
        && view.format() == Stored::Bf16
        && matches!(view.shape(), [_, c] if c % 32 == 0)
}

/// The storage of a tensor of a class (from the precision or a recipe).
type StorageOf<'a> = dyn Fn(&WeightView<'_>, TensorClass) -> Storage + 'a;

/// Collects placements and the jobs that fill them.
struct Planner<'w> {
    plan: ArenaPlan,
    jobs: Vec<Job<'w>>,
    groups: Vec<(WeightGroup, u64)>,
    file_bytes: u64,
    host_peak: u64,
    host_least: u64,
    streamed: usize,
    converted: usize,
    /// [`LoadOptions::router_apart`].
    router_apart: bool,
}

/// Rows converted per piece when a matrix is converted in pieces.
const PIECE_BYTES: u64 = 32 << 20;
/// Experts reordered and uploaded per batch.
const EXPERT_BATCH: usize = 32;
/// Bytes the readers of the weight files may be ahead: enough for the disk to go on while the
/// buffers are made and a large matrix is packed. A start leaves four times as much free
/// ([`crate::headroom::HOST_MARGIN`]).
const AHEAD: usize = 4 << 30;

impl<'w> Planner<'w> {
    fn add_group(&mut self, g: WeightGroup, bytes: u64) {
        match self.groups.iter_mut().find(|(x, _)| *x == g) {
            Some((_, b)) => *b += bytes,
            None => self.groups.push((g, bytes)),
        }
    }

    fn stacked(
        &mut self,
        name: &str,
        group: WeightGroup,
        parts: &[(&'w WeightView<'w>, Storage)],
        rp: RowPlan,
    ) -> Result<MatrixRef> {
        let mut rows = 0u32;
        let mut cols = None;
        let mut format = None;
        let mut list = Vec::new();
        for (view, storage) in parts {
            let [r, c] = view.shape() else {
                return Err(Error::Range(format!("`{}` is not a matrix", view.name())));
            };
            let f = planned_format(view, *storage);
            if format.is_some_and(|x| x != f) || cols.is_some_and(|x| x != *c as u32) {
                return Err(Error::Range(format!(
                    "`{name}`: stacked matrices differ in format or width"
                )));
            }
            format = Some(f);
            cols = Some(*c as u32);
            list.push(Part {
                view,
                storage: *storage,
                first_row: rows,
            });
            rows += *r as u32;
            self.file_bytes +=
                view.raw().len() as u64 + view.scales().map_or(0, |s| s.raw().len() as u64);
            let raw = is_raw(view, f);
            if raw {
                self.streamed += 1;
            } else {
                self.converted += 1;
                // A matrix with block scales is converted at once (codes,
                // scales and the packed records); one without in pieces.
                let whole = (*r as u64) * (*c as u64);
                let packed = whole * u64::from(f.row_words(*c as u32)) * 4 / *c as u64;
                let peak = if matches!(storage, Storage::Packed(..)) {
                    // Planes and records of the whole tensor.
                    self.host_least = self.host_least.max(packed);
                    2 * packed + PIECE_BYTES
                } else if view.scales().is_some() || *storage == Storage::AsStored {
                    self.host_least = self.host_least.max(packed);
                    whole * 4 + packed
                } else {
                    PIECE_BYTES * 3
                };
                self.host_peak = self.host_peak.max(peak);
            }
        }
        let (Some(format), Some(cols)) = (format, cols) else {
            return Err(Error::Range(format!("`{name}`: no matrix")));
        };
        let unit = u64::from(format.row_words(cols)) * 4;
        let placement = self.plan.place(name, u64::from(rows), unit)?;
        self.add_group(group, u64::from(rows) * unit);
        self.jobs.push(Job::Matrix {
            placement,
            format,
            parts: list,
        });
        Ok(MatrixRef {
            placement,
            format,
            rows,
            cols,
            plan: rp,
        })
    }

    fn matrix(
        &mut self,
        name: &str,
        group: WeightGroup,
        view: &'w WeightView<'w>,
        storage: Storage,
        rp: RowPlan,
    ) -> Result<MatrixRef> {
        self.stacked(name, group, &[(view, storage)], rp)
    }

    fn matref(
        &mut self,
        name: &str,
        group: WeightGroup,
        parts: &[(&'w WeightView<'w>, Storage)],
    ) -> Result<MatRef> {
        let r = self.stacked(name, group, parts, RowPlan::WIDE)?;
        Ok(MatRef {
            format: r.format,
            rows: r.rows,
            cols: r.cols,
            placement: r.placement,
        })
    }

    fn attn(
        &mut self,
        name: &str,
        group: WeightGroup,
        w: &'w CoreAttn<'w>,
        st: &StorageOf<'_>,
    ) -> Result<(AttnPlacement, Vec<f32>)> {
        let a = |v| st(v, TensorClass::Attention);
        let i = |v| st(v, TensorClass::Indexer);
        let mut norms = Vec::new();
        for n in [
            &w.q_norm_weight,
            &w.q_norm_bias,
            &w.k_norm_weight,
            &w.k_norm_bias,
        ] {
            norms.extend(floats(n)?);
        }
        Ok((
            AttnPlacement {
                qkv: self.matref(
                    &format!("{name}.qkv"),
                    group,
                    &[(&w.wq, a(&w.wq)), (&w.wk, a(&w.wk)), (&w.wv, a(&w.wv))],
                )?,
                idx_kw: self.matref(
                    &format!("{name}.idx_kw"),
                    group,
                    &[
                        (&w.indexer_wk, i(&w.indexer_wk)),
                        (&w.weights_proj, i(&w.weights_proj)),
                    ],
                )?,
                idx_q: self.matref(
                    &format!("{name}.idx_q"),
                    group,
                    &[(&w.indexer_wq, i(&w.indexer_wq))],
                )?,
                wo: self.matref(&format!("{name}.wo"), group, &[(&w.wo, a(&w.wo))])?,
            },
            norms,
        ))
    }

    fn experts(
        &mut self,
        name: &str,
        group: WeightGroup,
        moe: &'w MoeWeights<'w>,
        shape: &MoeShape,
    ) -> Result<usize> {
        let es = shape.experts_shape();
        let n = moe.expert_w1.len();
        if n != shape.experts as usize || moe.expert_w2.len() != n {
            return Err(Error::Range(format!("{name}: expert count")));
        }
        let unit = u64::from(es.record_words()) * 4;
        let placement = self
            .plan
            .place(&format!("{name}.experts"), n as u64, unit)?;
        self.add_group(group, n as u64 * unit);
        for v in moe.expert_w1.iter().chain(&moe.expert_w2) {
            self.file_bytes +=
                v.raw().len() as u64 + v.scales().map_or(0, |s| s.raw().len() as u64);
        }
        self.converted += 2 * n;
        self.host_peak = self.host_peak.max(EXPERT_BATCH as u64 * unit * 2);
        // One batch is written while the other one is copied.
        let at_once = n.min(2 * EXPERT_BATCH) as u64 * unit;
        self.host_least = self.host_least.max(at_once);
        self.jobs.push(Job::Experts { placement, moe });
        Ok(placement)
    }

    fn moe_matrices(
        &mut self,
        name: &str,
        group: WeightGroup,
        w: &'w MoeWeights<'w>,
        st: &StorageOf<'_>,
        plans: &TrunkPlans,
    ) -> Result<MoeMatrices> {
        let gs = st(&w.gate, TensorClass::Router);
        let ds = st(&w.down, TensorClass::Latent);
        let us = st(&w.up, TensorClass::Latent);
        let one = !self.router_apart && planned_format(&w.gate, gs) == planned_format(&w.down, ds);
        let (gate, down) = if one {
            (
                self.stacked(
                    &format!("{name}.gate_down"),
                    group,
                    &[(&w.gate, gs), (&w.down, ds)],
                    plans.input,
                )?,
                None,
            )
        } else {
            (
                self.matrix(&format!("{name}.gate"), group, &w.gate, gs, plans.input)?,
                Some(self.matrix(&format!("{name}.down"), group, &w.down, ds, plans.input)?),
            )
        };
        let up = self.matrix(&format!("{name}.up"), group, &w.up, us, plans.input)?;
        let shared_w1 = self.matrix(
            &format!("{name}.shared_w1"),
            group,
            &w.shared_w1,
            st(&w.shared_w1, TensorClass::SharedExpert),
            plans.input,
        )?;
        let shared_w2 = self.matrix(
            &format!("{name}.shared_w2"),
            group,
            &w.shared_w2,
            st(&w.shared_w2, TensorClass::SharedExpert),
            plans.w2,
        )?;
        Ok(MoeMatrices {
            gate,
            down,
            up,
            shared_w1,
            shared_w2,
            experts: 0,
        })
    }
}

fn moe_params(w: &MoeWeights<'_>, shortcut: Option<Vec<f32>>, c: &ConnParams) -> Result<MoeParams> {
    Ok(MoeParams {
        shortcut_factors: shortcut.unwrap_or_default(),
        shortcut_gain: floats(&w.shortcut_norm)?,
        read_factors: c.read.clone(),
        norm_gain: c.gain.clone(),
        keep: c.keep.clone(),
        write: c.write.clone(),
        router_bias: floats(&w.router_bias)?,
        latent_gain: floats(&w.norm)?,
    })
}

/// Where every word of a standard expert record goes in `layout`: the
/// permutation `std word -> layout word` ([`moe_twin::variant2`]).
fn layout_map(shape: ExpertShape, layout: moe_twin::variant2::Layout) -> Vec<u32> {
    use moe_twin::variant2::{
        DownLayout, UpLayout, c32_code, c32_scale, chunks, grouped_code, grouped_scale, t64_code,
        t64_scale,
    };
    let s = shape;
    let mut map: Vec<u32> = (0..s.record_words()).collect();
    let rw = s.w1_row_words();
    let (nblk, cw) = (s.latent / 32, s.latent / 8);
    if layout.up != UpLayout::Std {
        for r in 0..s.hidden {
            for b in 0..nblk {
                for w in 0..4 {
                    map[(r * rw + b * 4 + w) as usize] = if layout.up == UpLayout::T64 {
                        t64_code(s, r, b, w)
                    } else {
                        c32_code(s, r, b, w)
                    };
                }
            }
            for k in 0..chunks(s) {
                map[(r * rw + cw + k) as usize] = if layout.up == UpLayout::T64 {
                    t64_scale(s, r, k)
                } else {
                    c32_scale(s, r, k)
                };
            }
        }
    }
    if let DownLayout::Grouped(dg) = layout.down {
        let (co, so) = (s.w2_code_offset(), s.w2_scale_offset());
        let (colw, sb) = (s.w2_col_words(), s.w2_scale_block_words());
        for c in 0..s.hidden {
            for j in 0..colw {
                map[(co + c * colw + j) as usize] = grouped_code(s, dg, c, j);
            }
        }
        for cb in 0..s.hidden / 32 {
            for i in 0..sb {
                map[(so + cb * sb + i) as usize] = grouped_scale(s, cb, i);
            }
        }
    }
    map
}

/// Rearranges a standard expert record into `layout` (a permutation of its
/// words, the same as `moe_twin::variant2::repack`).
pub fn to_layout(shape: ExpertShape, layout: moe_twin::variant2::Layout, rec: &mut [u32]) {
    let std = rec.to_vec();
    for (from, to) in layout_map(shape, layout).iter().enumerate() {
        rec[*to as usize] = std[from];
    }
}

/// The inverse of [`to_layout`].
pub fn from_layout(shape: ExpertShape, layout: moe_twin::variant2::Layout, rec: &mut [u32]) {
    let laid = rec.to_vec();
    for (from, to) in layout_map(shape, layout).iter().enumerate() {
        rec[from] = laid[*to as usize];
    }
}

/// Decodes rows `first..first + n` of a bfloat16 matrix without scales.
fn bf16_rows(view: &WeightView<'_>, cols: usize, first: usize, n: usize) -> Vec<f32> {
    let raw = &view.raw()[first * cols * 2..(first + n) * cols * 2];
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16))
        .collect()
}

/// The layout of a model: placements, jobs and everything the device model
/// keeps, before anything is allocated.
struct Layout<'w> {
    planner: Planner<'w>,
    embedding: MatRef,
    output: MatRef,
    readout: (Vec<f32>, Vec<f32>),
    blocks: Vec<DeviceBlock>,
    mtp: Option<DeviceMtp>,
    gdp: GdpShape,
    moe: MoeShape,
    plans: TrunkPlans,
    embedding_bytes: u64,
}

impl<'w> Layout<'w> {
    fn memory_plan(&self, opts: &LoadOptions) -> MemoryPlan {
        let mut groups = Vec::new();
        for g in WeightGroup::ALL {
            if let Some((_, b)) = self.planner.groups.iter().find(|(x, _)| *x == g) {
                groups.push((g, *b));
            }
        }
        let chunks = self.planner.plan.chunk_bytes();
        let staging = 64u64 << 20;
        // The largest copy for prompts stays until the load ends.
        let copies = opts.prompt_copies.map_or(0, |blocks| {
            let (matrices, _) = resident::matrices(&self.blocks, blocks);
            let bytes = |m: &MatrixRef| u64::from(m.rows) * u64::from(m.cols) * 2;
            matrices.iter().map(bytes).max().unwrap_or(0)
        });
        let readers = match (opts.readers, &opts.check_weights) {
            (0, Some(_)) => READERS,
            (n, _) => n,
        };
        let reading = (readers * moe_format::readahead::PIECE) as u64;
        MemoryPlan {
            groups,
            weight_bytes: chunks.iter().sum(),
            buffers: chunks.len(),
            largest_buffer: chunks.iter().copied().max().unwrap_or(0),
            file_bytes: self.planner.file_bytes,
            host_peak_bytes: self.planner.host_peak + staging + PIECE_BYTES + copies + reading,
            host_least_bytes: self.planner.host_least,
            streamed_tensors: self.planner.streamed,
            converted_tensors: self.planner.converted,
        }
    }
}

fn layout<'w>(
    checkpoint: &MistralCheckpoint,
    desc: &ModelDesc,
    weights: &'w ModelWeights<'w>,
    opts: &LoadOptions,
    plan: ArenaPlan,
) -> Result<Layout<'w>> {
    let p = &opts.precision;
    let st = |view: &WeightView<'_>, class: TensorClass| match &opts.recipe {
        Some(r) => Storage::Packed(moe_pack::recipe_format(checkpoint, r, view), r.scale_search),
        None => p.of(class),
    };
    let plans = TrunkPlans::default();
    let mut planner = Planner {
        plan,
        jobs: Vec::new(),
        groups: Vec::new(),
        file_bytes: 0,
        host_peak: 0,
        host_least: 0,
        streamed: 0,
        converted: 0,
        router_apart: opts.router_apart,
    };
    let gdp = GdpShape {
        heads: desc.gdp.heads as u32,
        key_dim: desc.gdp.key_dim as u32,
        value_dim: desc.gdp.value_dim as u32,
        steps: desc.gdp.householder as u32,
        taps: desc.gdp.kernel as u32,
    };
    let moe = MoeShape {
        d: desc.dim as u32,
        streams: desc.streams as u32,
        experts: desc.moe.experts as u32,
        top_k: desc.moe.top_k as u32,
        latent: desc.moe.latent as u32,
        hidden: desc.moe.hidden as u32,
        shared_hidden: desc.moe.shared_hidden as u32,
        routed_scale: desc.moe.routed_scale,
        eps: desc.norm_eps,
        clamp: desc.act_clamp,
    };
    let d = desc.dim as u32;
    // Embedding: bfloat16 rows; the kernel reads them straight.
    if planned_format(&weights.embedding, Storage::Exact) != WeightFormat::BF16
        || !is_raw(&weights.embedding, WeightFormat::BF16)
    {
        return Err(Error::Plan("the embedding table must be bfloat16".into()));
    }
    let embedding = planner.matref(
        "tok_embeddings",
        WeightGroup::Embedding,
        &[(&weights.embedding, Storage::Exact)],
    )?;
    let embedding_bytes = u64::from(embedding.rows) * u64::from(embedding.cols) * 2;
    let output = planner.matref(
        "output",
        WeightGroup::Head,
        &[(&weights.output, st(&weights.output, TensorClass::Head))],
    )?;
    let mut blocks = Vec::new();
    let trunk = WeightGroup::Trunk;
    for (bi, block) in weights.blocks.iter().enumerate() {
        let name = format!("layers.{}", block.mixer_position);
        let mc = conn(&block.mixer_connection, desc.max_forget)?;
        let mixer = match &block.mixer {
            MixerWeights::Gdp(w) => {
                let s = |v| st(v, TensorClass::GdpInput);
                let proj = planner.stacked(
                    &format!("{name}.proj"),
                    trunk,
                    &[
                        (&w.wq, s(&w.wq)),
                        (&w.wk, s(&w.wk)),
                        (&w.wv, s(&w.wv)),
                        (&w.wo_gate, s(&w.wo_gate)),
                        (&w.w_decay, s(&w.w_decay)),
                        (&w.w_beta, s(&w.w_beta)),
                    ],
                    plans.input,
                )?;
                let wo = planner.matrix(
                    &format!("{name}.wo"),
                    trunk,
                    &w.wo,
                    st(&w.wo, TensorClass::GdpOutput),
                    plans.wo,
                )?;
                let mut taps = floats(&w.conv_q)?;
                taps.extend(floats(&w.conv_k)?);
                taps.extend(floats(&w.conv_v)?);
                DeviceMixer::Gdp {
                    proj,
                    wo,
                    params: GdpParams {
                        read_factors: mc.read.clone(),
                        norm_gain: mc.gain.clone(),
                        taps,
                        neg_exp_a: neg_exp(&floats(&w.a_log)?),
                        dt_bias: floats(&w.dt_bias)?,
                        out_gain: floats(&w.o_norm)?,
                        keep: mc.keep.clone(),
                        write: mc.write.clone(),
                    },
                }
            }
            MixerWeights::Attention(w) => {
                let (at, norms) = planner.attn(&name, trunk, w, &st)?;
                DeviceMixer::Attention {
                    at,
                    norms,
                    conn: mc,
                }
            }
        };
        let ffn = match &block.ffn {
            None => None,
            Some((q, c, FfnWeights::Dense(w))) => {
                let c = conn(c, desc.max_forget)?;
                let w1 = planner.matrix(
                    &format!("layers.{q}.w1"),
                    trunk,
                    &w.w1,
                    st(&w.w1, TensorClass::DenseFfn),
                    plans.input,
                )?;
                let w2 = planner.matrix(
                    &format!("layers.{q}.w2"),
                    trunk,
                    &w.w2,
                    st(&w.w2, TensorClass::DenseFfn),
                    plans.w2,
                )?;
                Some((
                    *q,
                    DeviceFfn::Dense {
                        w1,
                        w2,
                        params: FfnParams {
                            read_factors: c.read,
                            norm_gain: c.gain,
                            keep: c.keep,
                            write: c.write,
                        },
                    },
                ))
            }
            Some((q, c, FfnWeights::Moe(w))) => {
                let c = conn(c, desc.max_forget)?;
                let lname = format!("layers.{q}");
                let mut mats = planner.moe_matrices(&lname, trunk, w, &st, &plans)?;
                mats.experts = planner.experts(&lname, WeightGroup::Experts, w, &moe)?;
                let shortcut = match &w.shortcut_read_logit {
                    Some(v) => floats(v)?
                        .iter()
                        .map(|r| moe_twin::mathfn::sigmoid(*r))
                        .collect(),
                    None => {
                        return Err(Error::Range(format!(
                            "block {bi}: the shortcut read logits are missing"
                        )));
                    }
                };
                Some((
                    *q,
                    DeviceFfn::Moe {
                        mats,
                        params: moe_params(w, Some(shortcut), &c)?,
                    },
                ))
            }
        };
        blocks.push(DeviceBlock {
            mixer_position: block.mixer_position,
            mixer,
            ffn,
        });
    }
    let readout: (Vec<f32>, Vec<f32>) = (
        floats(&weights.readout_logit)?
            .iter()
            .map(|r| moe_twin::mathfn::sigmoid(*r))
            .collect(),
        floats(&weights.final_norm)?,
    );
    if readout.0.len() != desc.streams || readout.1.len() != d as usize {
        return Err(Error::Range("final read: sizes".into()));
    }
    let mtp = match (&weights.mtp, &desc.mtp) {
        (Some(m), Some(_)) => {
            let g = WeightGroup::MtpDense;
            let one = |planner: &mut Planner<'w>, name: &str, v: &'w WeightView<'w>, c| {
                planner.matref(name, g, &[(v, st(v, c))])
            };
            let linear = one(
                &mut planner,
                "mtp.linear",
                &m.linear,
                TensorClass::MtpLinear,
            )?;
            let gate = one(&mut planner, "mtp.gate", &m.moe.gate, TensorClass::Router)?;
            let down = one(&mut planner, "mtp.down", &m.moe.down, TensorClass::Latent)?;
            let up = one(&mut planner, "mtp.up", &m.moe.up, TensorClass::Latent)?;
            let shared_w1 = one(
                &mut planner,
                "mtp.shared_w1",
                &m.moe.shared_w1,
                TensorClass::SharedExpert,
            )?;
            let shared_w2 = one(
                &mut planner,
                "mtp.shared_w2",
                &m.moe.shared_w2,
                TensorClass::SharedExpert,
            )?;
            let (attn_at, attn_norms) = planner.attn("mtp.attn", g, &m.attn, &st)?;
            let placement = planner.experts("mtp", WeightGroup::MtpExperts, &m.moe, &moe)?;
            let mut gains = Vec::new();
            for v in [
                &m.norm_e,
                &m.norm_h,
                &m.attention_norm,
                &m.moe.shortcut_norm,
                &m.ffn_norm,
                &m.moe.norm,
                &m.norm,
            ] {
                gains.extend(floats(v)?);
            }
            Some(DeviceMtp {
                at: crate::mtp::MtpPlacement {
                    linear,
                    gate,
                    down,
                    up,
                    shared_w1,
                    shared_w2,
                    attn: attn_at,
                    experts: placement,
                },
                gains,
                router_bias: floats(&m.moe.router_bias)?,
                attn_norms,
            })
        }
        _ => None,
    };
    Ok(Layout {
        planner,
        embedding,
        output,
        readout,
        blocks,
        mtp,
        gdp,
        moe,
        plans,
        embedding_bytes,
    })
}

/// Uploads `words` (whole row records of `row_words` words) at unit
/// `first_unit`, converting at most [`PIECE_BYTES`] to bytes at a time.
#[allow(clippy::too_many_arguments)]
fn upload_words(
    arena: &mut Arena,
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    placement: usize,
    first_unit: u64,
    words: &[u32],
    row_words: usize,
    mode: UploadMode,
) -> Result<()> {
    let rows_per = ((PIECE_BYTES as usize / 4) / row_words.max(1)).max(1);
    for (i, piece) in words.chunks(rows_per * row_words).enumerate() {
        arena.upload_units(
            gpu,
            kernels,
            placement,
            first_unit + (i * rows_per) as u64,
            &as_bytes(piece),
            mode,
        )?;
    }
    Ok(())
}

/// Runs one upload job; returns the device bytes it wrote.
#[allow(clippy::too_many_arguments)]
fn run_job(
    arena: &mut Arena,
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    job: &Job<'_>,
    mode: UploadMode,
    experts: &ExpertPacker,
    report: &mut LoadReport,
    cache: Option<&moe_pack::PackCache>,
    gate: &Gate<'_>,
    (copies, threads, converter): (&Copies, usize, &mut prompt_weights::Converter),
) -> Result<()> {
    if let Job::Matrix { .. } = job {
        let t = Instant::now();
        gate.wait(job_spans(job, cache.is_some(), copies));
        report.read_wait_seconds += t.elapsed().as_secs_f64();
    }
    match job {
        Job::Matrix {
            placement,
            format,
            parts,
        } => {
            for part in parts {
                let view = part.view;
                let [rows, cols] = view.shape() else {
                    return Err(Error::Range(format!("`{}` is not a matrix", view.name())));
                };
                let (rows, cols) = (*rows, *cols);
                let row_words = format.row_words(cols as u32) as usize;
                let row_bytes = row_words * 4;
                let first = u64::from(part.first_row);
                if is_raw(view, *format) {
                    // The stored bytes are the records: straight from the mapping.
                    let raw = view.raw();
                    if raw.len() != rows * row_bytes {
                        return Err(Error::Range(format!("`{}`: size", view.name())));
                    }
                    let rows_per = (PIECE_BYTES as usize / row_bytes).max(1) * 2;
                    for (i, piece) in raw.chunks(rows_per * row_bytes).enumerate() {
                        arena.upload_units(
                            gpu,
                            kernels,
                            *placement,
                            first + (i * rows_per) as u64,
                            piece,
                            mode,
                        )?;
                    }
                    report.streamed_bytes += raw.len() as u64;
                } else if let (Storage::Int(bits), None, Stored::Bf16) =
                    (part.storage, view.scales(), view.format())
                {
                    // Converted in pieces of rows.
                    let rows_per = (PIECE_BYTES as usize / (cols * 4)).max(1);
                    let mut r = 0;
                    while r < rows {
                        let n = rows_per.min(rows - r);
                        let values = bf16_rows(view, cols, r, n);
                        let m = pack_int(n as u32, cols as u32, &values, bits)?;
                        upload_words(
                            arena,
                            gpu,
                            kernels,
                            *placement,
                            first + r as u64,
                            &m.words,
                            row_words,
                            mode,
                        )?;
                        r += n;
                    }
                } else {
                    let cached = match cache {
                        Some(c) => pack_view_from_cache(view, part.storage, c)?,
                        None => None,
                    };
                    let m = match cached {
                        Some(m) => {
                            report.pack_cache_tensors += 1;
                            m
                        }
                        None => pack_view(view, part.storage)?,
                    };
                    if m.format != *format || m.rows as usize != rows {
                        return Err(Error::Check(format!(
                            "`{}`: packed as {:?} x {}, planned {:?} x {rows}",
                            view.name(),
                            m.format,
                            m.rows,
                            format
                        )));
                    }
                    upload_words(
                        arena, gpu, kernels, *placement, first, &m.words, row_words, mode,
                    )?;
                }
                report.dense_bytes += (rows * row_bytes) as u64;
            }
            if let Some((buffer, order)) = copies.get(placement) {
                let t = Instant::now();
                let views: Vec<&WeightView<'_>> = parts.iter().map(|p| p.view).collect();
                let copy = converter.copy(&views, *order, threads)?;
                report.prompt_convert_seconds += t.elapsed().as_secs_f64();
                let bytes = prompt_weights::bytes(copy);
                arena.upload_buffer(gpu, *buffer, &bytes, mode)?;
                report.prompt_copy_bytes += bytes.len() as u64;
                report.prompt_copy_seconds += t.elapsed().as_secs_f64();
            }
        }
        Job::Experts { placement, moe } => {
            let n = moe.expert_w1.len();
            let mut bytes = 0;
            experts.batches(moe, gate, report, |first, words| {
                let data = as_bytes(words);
                bytes += data.len() as u64;
                arena.upload_units(gpu, kernels, *placement, first as u64, &data, mode)?;
                Ok(())
            })?;
            report.expert_bytes += bytes;
            report.experts += n as u64;
        }
    }
    Ok(())
}

/// Buffers of the copies for prompts by placement, and how the values lie in each.
type Copies = std::collections::BTreeMap<usize, (BufferId, prompt_weights::Order)>;

/// The stored tensors `job` reads from the checkpoint, in the order of their use. Matrices that
/// come from a `moe-pack` cache are left out.
fn job_spans<'w>(job: &Job<'w>, cached: bool, copies: &Copies) -> Vec<&'w [u8]> {
    let mut spans = Vec::new();
    match job {
        Job::Matrix {
            placement,
            format,
            parts,
        } => {
            // The copies for prompts need what is stored.
            let cached = cached && !copies.contains_key(placement);
            for part in parts {
                let view = part.view;
                let packed = matches!(part.storage, Storage::Packed(..));
                if is_raw(view, *format) || !(cached && packed) {
                    spans.push(view.raw());
                    spans.extend(view.scales().map(|s| s.raw()));
                }
            }
        }
        Job::Experts { moe, .. } => spans.extend(expert_spans(moe, 0..moe.expert_w1.len())),
    }
    spans
}

fn damaged(e: moe_pack::Error) -> Error {
    match e {
        moe_pack::Error::Damaged(m) => Error::Damaged(m),
        e => Error::Io(e.to_string()),
    }
}

/// The stored tensors of some experts.
fn expert_spans<'w>(moe: &MoeWeights<'w>, experts: std::ops::Range<usize>) -> Vec<&'w [u8]> {
    experts
        .flat_map(|e| [&moe.expert_w1[e], &moe.expert_w2[e]])
        .flat_map(|w| std::iter::once(w.raw()).chain(w.scales().map(|s| s.raw())))
        .collect()
}

/// How much the device can still take, from the heaps its buffers come
/// from: the budget the driver reports minus what this process uses, or
/// the heap size minus what this device allocated when there is no budget.
pub fn device_room(gpu: &Gpu) -> (u64, serde_json::Value) {
    let heaps = gpu.memory_heaps();
    let allocated = gpu.allocated_bytes();
    let mut room = 0u64;
    let mut list = Vec::new();
    for h in &heaps {
        let free = match (h.budget, h.usage) {
            (Some(b), Some(u)) => b.saturating_sub(u),
            _ => h.size.saturating_sub(allocated),
        };
        room += free;
        list.push(serde_json::json!({
            "heap": h.heap,
            "size": h.size,
            "device_local": h.device_local,
            "budget": h.budget,
            "usage": h.usage,
            "room": free,
        }));
    }
    (room, serde_json::Value::Array(list))
}

impl DeviceModel {
    /// Loads the checkpoint in `dir` onto the device.
    pub fn load(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        dir: &Path,
        opts: &LoadOptions,
    ) -> Result<DeviceModel> {
        Self::load_with(gpu, kernels, dir, opts, &mut |_| {})
    }

    /// The memory plan of a load, from the tensor headers alone: nothing is
    /// allocated and no weight is read (small vectors such as norm gains
    /// excepted). `chunk_limit` is the buffer size limit of the arena.
    pub fn plan(
        checkpoint: &MistralCheckpoint,
        opts: &LoadOptions,
        chunk_limit: u64,
    ) -> Result<MemoryPlan> {
        let bad = |e: &dyn std::fmt::Display| Error::Range(format!("checkpoint: {e}"));
        let desc = ModelDesc::from_params(checkpoint.params()).map_err(|e| bad(&e))?;
        let weights = ModelWeights::bind(checkpoint, &desc).map_err(|e| bad(&e))?;
        let plan = ArenaPlan::new(opts.chunk_limit.unwrap_or(chunk_limit), 2 << 20)?;
        Ok(layout(checkpoint, &desc, &weights, opts, plan)?.memory_plan(opts))
    }

    /// Loads the checkpoint in `dir` onto the device and reports progress.
    ///
    /// The memory plan is made first, from the headers; the load stops
    /// before allocating anything when the plan plus
    /// [`LoadOptions::reserve_bytes`] exceeds [`LoadOptions::max_device_bytes`]
    /// or the room the device reports. Tensors are then read through the
    /// mapping of the files and uploaded one at a time; only conversions
    /// (FP8 rounding, integer packing, the reordering of experts) pass
    /// through the host heap, in pieces.
    pub fn load_with(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        dir: &Path,
        opts: &LoadOptions,
        progress: &mut dyn FnMut(&LoadProgress),
    ) -> Result<DeviceModel> {
        let start = Instant::now();
        let bad = |e: &dyn std::fmt::Display| Error::Range(format!("checkpoint: {e}"));
        let checkpoint = MistralCheckpoint::open(dir).map_err(|e| bad(&e))?;
        let desc = ModelDesc::from_params(checkpoint.params()).map_err(|e| bad(&e))?;
        let weights = ModelWeights::bind(&checkpoint, &desc).map_err(|e| bad(&e))?;
        let plan = match opts.chunk_limit {
            Some(limit) => ArenaPlan::new(limit, 4096)?,
            None => ArenaPlan::for_device(gpu.caps())?,
        };
        let mut lay = layout(&checkpoint, &desc, &weights, opts, plan)?;
        let memory = lay.memory_plan(opts);
        let need = memory.weight_bytes + opts.reserve_bytes;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        if let Some(max) = opts.max_device_bytes
            && need > max
        {
            return Err(Error::Plan(format!(
                "the model needs {:.2} GiB on the device ({:.2} GiB weights in {} buffers, {:.2} GiB for state and work), above the limit of {:.2} GiB",
                gib(need),
                gib(memory.weight_bytes),
                memory.buffers,
                gib(opts.reserve_bytes),
                gib(max)
            )));
        }
        // A small model keeps a small distance.
        let margin = crate::headroom::DEVICE_MARGIN.min(need / 2);
        gpu.wait_for_room(need, opts.host_margin)?;
        let (room, heaps) = device_room(gpu);
        if need + margin > room {
            return Err(Error::Plan(format!(
                "the model needs {:.2} GiB on the device ({:.2} GiB weights, {:.2} GiB for state and work) and {:.2} GiB of distance, the device has room for {:.2} GiB (heaps: {heaps})",
                gib(need),
                gib(memory.weight_bytes),
                gib(opts.reserve_bytes),
                gib(margin),
                gib(room)
            )));
        }
        let threads = if opts.threads == 0 {
            std::thread::available_parallelism().map_or(4, |n| n.get())
        } else {
            opts.threads
        };
        let es = lay.moe.experts_shape();
        let cache_start = Instant::now();
        let cache = match (&opts.recipe, &opts.pack, &opts.pack_cache) {
            (Some(recipe), Some(pack), _) => {
                if pack.recipe().hash() != recipe.hash() {
                    return Err(Error::Range("pack cache: made with another recipe".into()));
                }
                Some((pack.clone(), false))
            }
            (Some(recipe), None, Some(cdir)) => {
                open_pack_cache(&checkpoint, recipe, cdir, opts.write_pack_cache)?
                    .map(|(cache, written)| (std::sync::Arc::new(cache), written))
            }
            _ => None,
        };
        let cache_seconds = cache_start.elapsed().as_secs_f64();
        let mut report = LoadReport {
            embedding_bytes: lay.embedding_bytes,
            pack_cache: cache
                .as_ref()
                .and_then(|(c, _)| c.paths().next().map(Path::to_path_buf)),
            pack_cache_written: cache.as_ref().is_some_and(|(_, w)| *w),
            pack_cache_seconds: cache_seconds,
            ..LoadReport::default()
        };
        let total = memory.weight_bytes;
        let experts = ExpertPacker::new(es, opts.expert_layout, threads);
        let mut jobs = std::mem::take(&mut lay.planner.jobs);
        if crate::null_driver::enabled() {
            // Nothing computes with the weights: the checkpoint may be headers alone.
            jobs.clear();
        }
        // The upload submissions run under the abort limit of the caller,
        // like every other submission: the load changes no limit. An upload
        // submission copies at most the staging size, which is little device
        // work, but its wall clock includes the first use of fresh pages of
        // the target buffer, which a driver provides at submission and
        // which can take long for a large buffer. A caller whose limit is
        // too tight for that gets a safety stop here and decides itself: a
        // limit of its own for the load, or `UploadMode::Direct`, where the
        // host writes the pages and the upload submits nothing.
        // The buffers of the copies for prompts come after the arena; until then the places count.
        let (matrices, tiled) = match opts.prompt_copies {
            Some(blocks) => resident::matrices(&lay.blocks, blocks),
            None => Default::default(),
        };
        let none = BufferId(u32::MAX);
        let wanted: Copies = matrices
            .iter()
            .map(|m| {
                let order = if tiled.contains(&m.placement) {
                    prompt_weights::Order::Blocks
                } else {
                    prompt_weights::Order::Strips
                };
                (m.placement, (none, order))
            })
            .collect();
        let mut copies = wanted.clone();
        let spans: Vec<&[u8]> = jobs
            .iter()
            .flat_map(|job| job_spans(job, cache.is_some(), &wanted))
            .collect();
        let files = checkpoint.catalog().files();
        let plan = lay.planner.plan.clone();
        let mut placed = None;
        let mut upload_seconds = 0.0;
        // The readers are at work already while the driver provides the memory, which takes
        // seconds for a large model.
        let check = match &opts.check_weights {
            Some(keep) if !jobs.is_empty() => {
                Some(moe_pack::check::WeightCheck::new(files, keep).map_err(damaged)?)
            }
            _ => None,
        };
        let inspect = check.as_ref().map(|c| c as &dyn Inspect);
        let readers = match (opts.readers, inspect) {
            (0, Some(_)) => READERS,
            (n, _) => n,
        };
        let load = |gate: &Gate<'_>| -> Result<()> {
            let arena = placed.insert(Arena::create(gpu, plan)?);
            for m in &matrices {
                if let Some((buffer, _)) = copies.get_mut(&m.placement)
                    && *buffer == none
                {
                    let bytes = u64::from(m.rows) * u64::from(m.cols) * 2;
                    *buffer = gpu.create_buffer_uninit(bytes)?;
                }
            }
            let mut converter = prompt_weights::Converter::default();
            let up_start = Instant::now();
            let mut done = 0u64;
            for job in &jobs {
                let p = match job {
                    Job::Matrix { placement, .. } | Job::Experts { placement, .. } => *placement,
                };
                run_job(
                    arena,
                    gpu,
                    kernels,
                    job,
                    opts.upload,
                    &experts,
                    &mut report,
                    cache.as_ref().map(|(c, _)| &**c),
                    gate,
                    (&copies, threads, &mut converter),
                )?;
                if gate.refused() {
                    let fault = check.as_ref().and_then(|c| c.fault());
                    return Err(Error::Damaged(fault.unwrap_or_else(|| {
                        "a weight file could not be read, so its checksum is unknown".into()
                    })));
                }
                let pl = arena.plan().placement(p)?;
                done += pl.bytes();
                progress(&LoadProgress {
                    done_bytes: done,
                    total_bytes: total,
                    seconds: up_start.elapsed().as_secs_f64(),
                    name: pl.name.clone(),
                });
            }
            report.read_bytes = gate.read_bytes();
            upload_seconds = up_start.elapsed().as_secs_f64();
            Ok(())
        };
        let mut result = read_ahead_inspected(files, &spans, readers, AHEAD, inspect, load);
        // Before the first kernel runs.
        if let (true, Some(check)) = (result.is_ok(), check) {
            match check.finish() {
                Ok(checked) => report.checked = Some(checked),
                Err(e) => result = Err(damaged(e)),
            }
        }
        let arena = match (result, placed) {
            (Ok(()), Some(arena)) => arena,
            (result, placed) => {
                if let Some(arena) = placed.filter(|_| !gpu.is_lost()) {
                    arena.free(gpu);
                    for (buffer, _) in copies.values().filter(|c| c.0 != none) {
                        gpu.destroy_buffer(*buffer);
                    }
                }
                result?;
                return Err(Error::Check("the load made no buffers".into()));
            }
        };
        report.dense_bytes = report.dense_bytes.saturating_sub(report.embedding_bytes);
        report.upload_seconds = upload_seconds;
        report.arena_buffers = arena.plan().chunk_bytes().len();
        report.seconds = start.elapsed().as_secs_f64();
        Ok(DeviceModel {
            desc,
            arena,
            precision: opts.precision.clone(),
            embedding: lay.embedding,
            output: lay.output,
            readout: lay.readout,
            blocks: lay.blocks,
            mtp: lay.mtp,
            gdp: lay.gdp,
            moe: lay.moe,
            plans: lay.plans,
            report,
            memory,
            expert_layout: opts.expert_layout,
            pictures: None,
            prompt_copies: opts
                .prompt_copies
                .map(|_| resident::Cache::of(copies.iter().map(|(p, c)| (*p, c.0)).collect())),
        })
    }

    /// The copies for prompts that a load with `opts` makes, one after the other, without a device:
    /// name, matrices of the checkpoint, order, values, and the seconds the conversion took on
    /// [`LoadOptions::threads`] threads. `reordered`: only those whose order depends on
    /// `prefill.dense_blocks`.
    pub fn each_prompt_copy(
        dir: &Path,
        opts: &LoadOptions,
        reordered: bool,
        take: &mut prompt_weights::Take<'_>,
    ) -> Result<()> {
        let bad = |e: &dyn std::fmt::Display| Error::Range(format!("checkpoint: {e}"));
        let checkpoint = MistralCheckpoint::open(dir).map_err(|e| bad(&e))?;
        let desc = ModelDesc::from_params(checkpoint.params()).map_err(|e| bad(&e))?;
        let weights = ModelWeights::bind(&checkpoint, &desc).map_err(|e| bad(&e))?;
        let plan = ArenaPlan::new(
            opts.chunk_limit.unwrap_or(crate::device::BUFFER_LIMIT),
            2 << 20,
        )?;
        let lay = layout(&checkpoint, &desc, &weights, opts, plan)?;
        let (mut matrices, tiled) =
            resident::matrices(&lay.blocks, opts.prompt_copies == Some(true));
        if reordered {
            let (_, other) = resident::matrices(&lay.blocks, true);
            matrices.retain(|m| other.contains(&m.placement));
        }
        let mut converter = prompt_weights::Converter::default();
        for m in &matrices {
            let order = if tiled.contains(&m.placement) {
                prompt_weights::Order::Blocks
            } else {
                prompt_weights::Order::Strips
            };
            let parts = lay.planner.jobs.iter().find_map(|j| match j {
                Job::Matrix {
                    placement, parts, ..
                } if *placement == m.placement => Some(parts),
                _ => None,
            });
            let parts = parts.ok_or_else(|| Error::Check("a copy without a matrix".into()))?;
            let views: Vec<&WeightView<'_>> = parts.iter().map(|p| p.view).collect();
            // Read it, so that the time is that of the conversion.
            for v in &views {
                std::hint::black_box(
                    v.raw()
                        .iter()
                        .step_by(4096)
                        .map(|b| u64::from(*b))
                        .sum::<u64>(),
                );
            }
            let start = Instant::now();
            let copy = converter.copy(&views, order, opts.threads.max(1))?;
            let seconds = start.elapsed().as_secs_f64();
            let name = &lay.planner.plan.placement(m.placement)?.name;
            take((m.placement, name), &views, order, copy, seconds)?;
        }
        Ok(())
    }

    /// Releases the arena.
    pub fn free(self, gpu: &mut Gpu) {
        if let Some(c) = self.prompt_copies {
            c.free(gpu);
        }
        self.arena.free(gpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn integer_storage_keeps_the_largest_value_of_a_block() {
        let values: Vec<f32> = (0..64).map(|i| (i as f32 - 20.0) * 0.01).collect();
        let m = pack_int(1, 64, &values, 6).unwrap();
        // The largest magnitude of each block decodes exactly.
        let peak0 = m.element(0, 0) * m.scale(0, 0);
        assert!((peak0 - values[0]).abs() < 1e-6);
        for (c, want) in values.iter().enumerate() {
            let v = m.element(0, c) * m.scale(0, c / 32);
            assert!((v - want).abs() <= m.scale(0, c / 32) * 0.5 + 1e-7);
        }
        assert!(pack_int(1, 30, &values[..30], 6).is_err());
        assert_eq!(Precision::exact().of(TensorClass::Head), Storage::Exact);
        assert_eq!(Precision::fast().of(TensorClass::GdpInput), Storage::Int(4));
    }
}
