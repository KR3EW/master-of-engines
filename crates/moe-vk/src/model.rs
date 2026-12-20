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
use moe_format::{MistralCheckpoint, WeightFormat as Stored, WeightView};

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::attn::{AttnPlacement, AttnShape, AttnWeights, MatRef, matrix_from_view, stack};
use crate::device::Gpu;
use crate::error::{Error, Result};
use crate::ffn::FfnParams;
use crate::gdp::{GdpParams, GdpShape, neg_exp, stream_factors};
use crate::kernelgen::{ExpertShape, RowPlan, WeightFormat};
use crate::kernels::Kernels;
use crate::moe_block::{MoeMatrices, MoeParams, MoeShape};
use crate::pack::{PackedMatrix, ScaleData};
use crate::trunk::MatrixRef;
use crate::trunk_run::TrunkPlans;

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
    /// Buffer size limit of the arena (`None`: the device limit).
    pub chunk_limit: Option<u64>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        LoadOptions {
            precision: Precision::exact(),
            upload: UploadMode::GpuCopy,
            threads: 0,
            chunk_limit: None,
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
    pub expert_reorder_seconds: f64,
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

fn attn_weights(w: &CoreAttn<'_>, p: &Precision) -> Result<AttnWeights> {
    let a = p.of(TensorClass::Attention);
    let i = p.of(TensorClass::Indexer);
    let mut norms = Vec::new();
    for n in [
        &w.q_norm_weight,
        &w.q_norm_bias,
        &w.k_norm_weight,
        &w.k_norm_bias,
    ] {
        norms.extend(floats(n)?);
    }
    Ok(AttnWeights {
        qkv: stack(&[
            &pack_view(&w.wq, a)?,
            &pack_view(&w.wk, a)?,
            &pack_view(&w.wv, a)?,
        ])?,
        idx_kw: stack(&[
            &pack_view(&w.indexer_wk, i)?,
            &pack_view(&w.weights_proj, i)?,
        ])?,
        idx_q: pack_view(&w.indexer_wq, i)?,
        wo: pack_view(&w.wo, a)?,
        norms,
    })
}

/// A matrix waiting for its upload.
struct Pending {
    placement: usize,
    matrix: PackedMatrix,
}

/// Collects placements and the host data to upload.
struct Planner {
    plan: ArenaPlan,
    pending: Vec<Pending>,
}

impl Planner {
    fn matrix(&mut self, name: &str, m: PackedMatrix, rp: RowPlan) -> Result<MatrixRef> {
        let placement = self.plan.place(name, u64::from(m.rows), m.row_bytes())?;
        let r = MatrixRef {
            placement,
            format: m.format,
            rows: m.rows,
            cols: m.cols,
            plan: rp,
        };
        self.pending.push(Pending {
            placement,
            matrix: m,
        });
        Ok(r)
    }

    fn matref(&mut self, name: &str, m: PackedMatrix) -> Result<MatRef> {
        let r = self.matrix(name, m, RowPlan::WIDE)?;
        Ok(MatRef {
            format: r.format,
            rows: r.rows,
            cols: r.cols,
            placement: r.placement,
        })
    }

    fn attn(&mut self, name: &str, w: AttnWeights) -> Result<(AttnPlacement, Vec<f32>)> {
        Ok((
            AttnPlacement {
                qkv: self.matref(&format!("{name}.qkv"), w.qkv)?,
                idx_kw: self.matref(&format!("{name}.idx_kw"), w.idx_kw)?,
                idx_q: self.matref(&format!("{name}.idx_q"), w.idx_q)?,
                wo: self.matref(&format!("{name}.wo"), w.wo)?,
            },
            w.norms,
        ))
    }
}

/// The experts of one sublayer, uploaded after the arena exists.
struct ExpertJob<'a> {
    placement: usize,
    moe: &'a MoeWeights<'a>,
}

fn moe_matrices(
    planner: &mut Planner,
    name: &str,
    w: &MoeWeights<'_>,
    p: &Precision,
    shape: &MoeShape,
    plans: &TrunkPlans,
) -> Result<(MoeMatrices, usize)> {
    let gate = pack_view(&w.gate, p.of(TensorClass::Router))?;
    let down = pack_view(&w.down, p.of(TensorClass::Latent))?;
    let (gate, down) = if gate.format == down.format {
        (
            planner.matrix(
                &format!("{name}.gate_down"),
                stack(&[&gate, &down])?,
                plans.input,
            )?,
            None,
        )
    } else {
        (
            planner.matrix(&format!("{name}.gate"), gate, plans.input)?,
            Some(planner.matrix(&format!("{name}.down"), down, plans.input)?),
        )
    };
    let up = planner.matrix(
        &format!("{name}.up"),
        pack_view(&w.up, p.of(TensorClass::Latent))?,
        plans.input,
    )?;
    let shared_w1 = planner.matrix(
        &format!("{name}.shared_w1"),
        pack_view(&w.shared_w1, p.of(TensorClass::SharedExpert))?,
        plans.input,
    )?;
    let shared_w2 = planner.matrix(
        &format!("{name}.shared_w2"),
        pack_view(&w.shared_w2, p.of(TensorClass::SharedExpert))?,
        plans.w2,
    )?;
    let es = shape.experts_shape();
    if w.expert_w1.len() != shape.experts as usize || w.expert_w2.len() != shape.experts as usize {
        return Err(Error::Range(format!("{name}: expert count")));
    }
    let experts = planner.plan.place(
        &format!("{name}.experts"),
        u64::from(shape.experts),
        u64::from(es.record_words()) * 4,
    )?;
    Ok((
        MoeMatrices {
            gate,
            down,
            up,
            shared_w1,
            shared_w2,
            experts,
        },
        experts,
    ))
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

/// Reorders the experts of one sublayer on `threads` threads into records.
fn expert_records(w: &MoeWeights<'_>, shape: ExpertShape, threads: usize) -> Result<Vec<u32>> {
    let words = shape.record_words() as usize;
    let n = w.expert_w1.len();
    let mut out = vec![0u32; n * words];
    let per = n.div_ceil(threads.max(1)).max(1);
    let result: Result<()> = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_index, chunk) in out.chunks_mut(per * words).enumerate() {
            let first = chunk_index * per;
            handles.push(scope.spawn(move || -> Result<()> {
                for (i, rec) in chunk.chunks_mut(words).enumerate() {
                    let e = first + i;
                    let (w1, w2) = (&w.expert_w1[e], &w.expert_w2[e]);
                    let s1 = w1
                        .scales()
                        .ok_or_else(|| Error::Range(format!("`{}`: no scales", w1.name())))?;
                    let s2 = w2
                        .scales()
                        .ok_or_else(|| Error::Range(format!("`{}`: no scales", w2.name())))?;
                    moe_twin::expert::record_from_shipped(
                        shape,
                        w1.raw(),
                        s1.raw(),
                        w2.raw(),
                        s2.raw(),
                        rec,
                    )?;
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| Error::Check("expert reordering thread panicked".into()))??;
        }
        Ok(())
    });
    result?;
    Ok(out)
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

impl DeviceModel {
    /// Loads the checkpoint in `dir` onto the device.
    pub fn load(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        dir: &Path,
        opts: &LoadOptions,
    ) -> Result<DeviceModel> {
        let start = Instant::now();
        let bad = |e: &dyn std::fmt::Display| Error::Range(format!("checkpoint: {e}"));
        let checkpoint = MistralCheckpoint::open(dir).map_err(|e| bad(&e))?;
        let desc = ModelDesc::from_params(checkpoint.params()).map_err(|e| bad(&e))?;
        let weights = ModelWeights::bind(&checkpoint, &desc).map_err(|e| bad(&e))?;
        Self::from_weights(gpu, kernels, desc, &weights, opts, start)
    }

    fn from_weights(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        desc: ModelDesc,
        weights: &ModelWeights<'_>,
        opts: &LoadOptions,
        start: Instant,
    ) -> Result<DeviceModel> {
        let p = &opts.precision;
        let plans = TrunkPlans::default();
        let plan = match opts.chunk_limit {
            Some(limit) => ArenaPlan::new(limit, 4096)?,
            None => ArenaPlan::for_device(gpu.caps())?,
        };
        let mut planner = Planner {
            plan,
            pending: Vec::new(),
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
        let emb = pack_view(&weights.embedding, Storage::Exact)?;
        if emb.format != WeightFormat::BF16 {
            return Err(Error::Plan("the embedding table must be bfloat16".into()));
        }
        let embedding_bytes = emb.words.len() as u64 * 4;
        let embedding = planner.matref("tok_embeddings", emb)?;
        let output = planner.matref(
            "output",
            pack_view(&weights.output, p.of(TensorClass::Head))?,
        )?;
        let mut blocks = Vec::new();
        let mut experts: Vec<ExpertJob<'_>> = Vec::new();
        for (bi, block) in weights.blocks.iter().enumerate() {
            let name = format!("layers.{}", block.mixer_position);
            let mc = conn(&block.mixer_connection, desc.max_forget)?;
            let mixer = match &block.mixer {
                MixerWeights::Gdp(w) => {
                    let s = p.of(TensorClass::GdpInput);
                    let mut parts = Vec::new();
                    for v in [&w.wq, &w.wk, &w.wv, &w.wo_gate, &w.w_decay, &w.w_beta] {
                        parts.push(pack_view(v, s)?);
                    }
                    let refs: Vec<&PackedMatrix> = parts.iter().collect();
                    let proj =
                        planner.matrix(&format!("{name}.proj"), stack(&refs)?, plans.input)?;
                    let wo = planner.matrix(
                        &format!("{name}.wo"),
                        pack_view(&w.wo, p.of(TensorClass::GdpOutput))?,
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
                    let (at, norms) = planner.attn(&name, attn_weights(w, p)?)?;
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
                    let s = p.of(TensorClass::DenseFfn);
                    let w1 = planner.matrix(
                        &format!("layers.{q}.w1"),
                        pack_view(&w.w1, s)?,
                        plans.input,
                    )?;
                    let w2 = planner.matrix(
                        &format!("layers.{q}.w2"),
                        pack_view(&w.w2, s)?,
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
                    let (mats, placement) =
                        moe_matrices(&mut planner, &format!("layers.{q}"), w, p, &moe, &plans)?;
                    experts.push(ExpertJob { placement, moe: w });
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
                let linear = planner.matref(
                    "mtp.linear",
                    pack_view(&m.linear, p.of(TensorClass::MtpLinear))?,
                )?;
                let gate = planner.matref(
                    "mtp.gate",
                    pack_view(&m.moe.gate, p.of(TensorClass::Router))?,
                )?;
                let down = planner.matref(
                    "mtp.down",
                    pack_view(&m.moe.down, p.of(TensorClass::Latent))?,
                )?;
                let up =
                    planner.matref("mtp.up", pack_view(&m.moe.up, p.of(TensorClass::Latent))?)?;
                let shared_w1 = planner.matref(
                    "mtp.shared_w1",
                    pack_view(&m.moe.shared_w1, p.of(TensorClass::SharedExpert))?,
                )?;
                let shared_w2 = planner.matref(
                    "mtp.shared_w2",
                    pack_view(&m.moe.shared_w2, p.of(TensorClass::SharedExpert))?,
                )?;
                let (attn_at, attn_norms) = planner.attn("mtp.attn", attn_weights(&m.attn, p)?)?;
                let es = moe.experts_shape();
                let placement = planner.plan.place(
                    "mtp.experts",
                    m.moe.expert_w1.len() as u64,
                    u64::from(es.record_words()) * 4,
                )?;
                experts.push(ExpertJob {
                    placement,
                    moe: &m.moe,
                });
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

        // Allocate, then upload one tensor at a time.
        let mut arena = Arena::create(gpu, planner.plan)?;
        let up_start = Instant::now();
        let mut report = LoadReport {
            embedding_bytes,
            ..LoadReport::default()
        };
        let result = (|| -> Result<()> {
            for job in planner.pending.drain(..) {
                let bytes = words_to_bytes(&job.matrix.words);
                report.dense_bytes += bytes.len() as u64;
                arena.upload(gpu, kernels, job.placement, &bytes, opts.upload)?;
            }
            let threads = if opts.threads == 0 {
                std::thread::available_parallelism().map_or(4, |n| n.get())
            } else {
                opts.threads
            };
            let es = moe.experts_shape();
            for job in &experts {
                let t = Instant::now();
                let words = expert_records(job.moe, es, threads)?;
                report.expert_reorder_seconds += t.elapsed().as_secs_f64();
                report.experts += job.moe.expert_w1.len() as u64;
                let bytes = words_to_bytes(&words);
                report.expert_bytes += bytes.len() as u64;
                arena.upload(gpu, kernels, job.placement, &bytes, opts.upload)?;
            }
            Ok(())
        })();
        if let Err(e) = result {
            arena.free(gpu);
            return Err(e);
        }
        report.dense_bytes -= embedding_bytes;
        report.upload_seconds = up_start.elapsed().as_secs_f64();
        report.arena_buffers = arena.plan().chunk_bytes().len();
        report.seconds = start.elapsed().as_secs_f64();
        Ok(DeviceModel {
            desc,
            arena,
            precision: p.clone(),
            embedding,
            output,
            readout,
            blocks,
            mtp,
            gdp,
            moe,
            plans,
            report,
        })
    }

    /// Releases the arena.
    pub fn free(self, gpu: &mut Gpu) {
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
