//! The weights of a checkpoint decoded to `f32`, in the reading chosen by [`WeightMode`].

use std::sync::OnceLock;

use moe_core::desc::{AttnDesc, ModelDesc};
use moe_core::weights::{
    AttnWeights, Connection, FfnWeights, GdpWeights, MixerWeights, ModelWeights, MoeWeights,
};
use moe_format::mistral::{ExpertProj, Stack};
use moe_format::numeric::fp8;
use moe_format::{MistralCheckpoint, TensorKey, WeightFormat, WeightView};

use crate::error::Result;
use crate::math::{Mat, sigmoid};

/// Which reading of the linear weights with a `qscale_weight` sidecar is used (section 3.2 of
/// the model document).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WeightMode {
    /// Rounded to the FP8-E4M3 grid of their block scales at load time. Normative.
    Fp8,
    /// The stored BF16 values, scales ignored.
    Bf16,
}

impl WeightMode {
    /// The name used in golden file names (`fp8`, `bf16`).
    pub fn name(self) -> &'static str {
        match self {
            WeightMode::Fp8 => "fp8",
            WeightMode::Bf16 => "bf16",
        }
    }
}

/// Decodes a float tensor; in mode `Fp8` a tensor with block scales is rounded to its grid:
/// `e4m3(clamp(W / s, ±448)) · s`, ties to the even mantissa.
fn decode(view: &WeightView<'_>, mode: WeightMode) -> Result<Vec<f32>> {
    let mut values = view.decode_f32()?;
    if mode == WeightMode::Fp8
        && let WeightFormat::Bf16Fp8Grid { block } = view.format()
        && let Some(scales) = view.scales()
    {
        let scales = scales.decode_f32();
        let codes = fp8::encode_blocks(&values, &scales, block).map_err(moe_format::Error::from)?;
        fp8::decode_blocks(&codes, &scales, block, &mut values).map_err(moe_format::Error::from)?;
    }
    Ok(values)
}

fn mat(view: &WeightView<'_>, mode: WeightMode) -> Result<Mat> {
    let shape = view.shape();
    Ok(Mat::new(shape[0], shape[1], decode(view, mode)?))
}

/// The stream gates of one sublayer as the factors the forward pass multiplies with.
pub(crate) struct Conn {
    /// RMSNorm gain of the read.
    pub norm: Vec<f32>,
    /// `σ(read_logit)` per stream.
    pub read: Vec<f32>,
    /// `2 σ(write_logit)` per stream.
    pub write: Vec<f32>,
    /// `1 − φ σ(−retention_logit)` per stream.
    pub keep: Vec<f32>,
}

impl Conn {
    fn load(c: &Connection<'_>, max_forget: f32, mode: WeightMode) -> Result<Self> {
        Ok(Conn {
            norm: decode(&c.norm, mode)?,
            read: decode(&c.read_logit, mode)?
                .into_iter()
                .map(sigmoid)
                .collect(),
            write: decode(&c.write_logit, mode)?
                .into_iter()
                .map(|w| 2.0 * sigmoid(w))
                .collect(),
            keep: decode(&c.retention_logit, mode)?
                .into_iter()
                .map(|k| 1.0 - max_forget * sigmoid(-k))
                .collect(),
        })
    }
}

pub(crate) struct Gdp {
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo_gate: Mat,
    pub w_decay: Mat,
    pub w_beta: Mat,
    /// `[q_conv1d | k_conv1d | v_conv1d]` stacked along the channel axis, `[C, K]`.
    pub conv: Mat,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub o_norm: Vec<f32>,
    pub wo: Mat,
}

impl Gdp {
    fn load(w: &GdpWeights<'_>, mode: WeightMode) -> Result<Self> {
        let kernel = w.conv_q.shape()[1];
        let mut conv = decode(&w.conv_q, mode)?;
        conv.extend(decode(&w.conv_k, mode)?);
        conv.extend(decode(&w.conv_v, mode)?);
        Ok(Gdp {
            wq: mat(&w.wq, mode)?,
            wk: mat(&w.wk, mode)?,
            wv: mat(&w.wv, mode)?,
            wo_gate: mat(&w.wo_gate, mode)?,
            w_decay: mat(&w.w_decay, mode)?,
            w_beta: mat(&w.w_beta, mode)?,
            conv: Mat::new(conv.len() / kernel, kernel, conv),
            a_log: decode(&w.a_log, mode)?,
            dt_bias: decode(&w.dt_bias, mode)?,
            o_norm: decode(&w.o_norm, mode)?,
            wo: mat(&w.wo, mode)?,
        })
    }
}

pub(crate) struct Attn {
    pub desc: AttnDesc,
    pub wq: Mat,
    pub wk: Mat,
    pub wv: Mat,
    pub wo: Mat,
    pub q_norm_weight: Vec<f32>,
    pub q_norm_bias: Vec<f32>,
    pub indexer_wq: Mat,
    pub indexer_wk: Mat,
    pub k_norm_weight: Vec<f32>,
    pub k_norm_bias: Vec<f32>,
    pub weights_proj: Mat,
}

impl Attn {
    fn load(w: &AttnWeights<'_>, desc: AttnDesc, mode: WeightMode) -> Result<Self> {
        Ok(Attn {
            desc,
            wq: mat(&w.wq, mode)?,
            wk: mat(&w.wk, mode)?,
            wv: mat(&w.wv, mode)?,
            wo: mat(&w.wo, mode)?,
            q_norm_weight: decode(&w.q_norm_weight, mode)?,
            q_norm_bias: decode(&w.q_norm_bias, mode)?,
            indexer_wq: mat(&w.indexer_wq, mode)?,
            indexer_wk: mat(&w.indexer_wk, mode)?,
            k_norm_weight: decode(&w.k_norm_weight, mode)?,
            k_norm_bias: decode(&w.k_norm_bias, mode)?,
            weights_proj: mat(&w.weights_proj, mode)?,
        })
    }
}

pub(crate) struct Dense {
    pub w1: Mat,
    pub w2: Mat,
}

/// The two matrices of one routed expert, exact MXFP4 values.
pub(crate) struct Expert {
    pub w1: Mat,
    pub w2: Mat,
}

pub(crate) struct Moe {
    /// `σ(shortcut read logit)` per stream; `None` in the MTP block.
    pub shortcut_read: Option<Vec<f32>>,
    pub shortcut_norm: Vec<f32>,
    pub gate: Mat,
    pub router_bias: Vec<f32>,
    pub down: Mat,
    pub norm: Vec<f32>,
    pub up: Mat,
    pub shared_w1: Mat,
    pub shared_w2: Mat,
    /// Where the experts live in the checkpoint.
    stack: Stack,
    tensor_index: usize,
    /// Experts decoded on first use. The real model has 512 experts of 25 MB (as `f32`) per
    /// MoE sublayer; decoding all of them up front is not an option.
    experts: Vec<OnceLock<Expert>>,
}

impl Moe {
    fn load(
        w: &MoeWeights<'_>,
        stack: Stack,
        tensor_index: usize,
        mode: WeightMode,
    ) -> Result<Self> {
        let shortcut_read = match &w.shortcut_read_logit {
            Some(view) => Some(decode(view, mode)?.into_iter().map(sigmoid).collect()),
            None => None,
        };
        Ok(Moe {
            shortcut_read,
            shortcut_norm: decode(&w.shortcut_norm, mode)?,
            gate: mat(&w.gate, mode)?,
            router_bias: decode(&w.router_bias, mode)?,
            down: mat(&w.down, mode)?,
            norm: decode(&w.norm, mode)?,
            up: mat(&w.up, mode)?,
            shared_w1: mat(&w.shared_w1, mode)?,
            shared_w2: mat(&w.shared_w2, mode)?,
            stack,
            tensor_index,
            experts: (0..w.expert_w1.len()).map(|_| OnceLock::new()).collect(),
        })
    }
}

pub(crate) enum Mixer {
    Gdp(Gdp),
    Attention(Attn),
}

// One per block; boxing would only add an indirection.
#[allow(clippy::large_enum_variant)]
pub(crate) enum Ffn {
    Dense(Dense),
    Moe(Moe),
}

pub(crate) struct Block {
    pub mixer_position: usize,
    pub mixer_conn: Conn,
    pub mixer: Mixer,
    pub ffn: Option<(usize, Conn, Ffn)>,
}

pub(crate) struct Mtp {
    pub linear: Mat,
    pub norm: Vec<f32>,
    pub norm_e: Vec<f32>,
    pub norm_h: Vec<f32>,
    pub attention_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub attn: Attn,
    pub moe: Moe,
}

/// A model ready for the scalar forward pass.
pub struct RefModel {
    checkpoint: MistralCheckpoint,
    desc: ModelDesc,
    mode: WeightMode,
    pub(crate) embedding: Mat,
    pub(crate) output: Mat,
    pub(crate) final_norm: Vec<f32>,
    pub(crate) readout: Vec<f32>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) mtp: Option<Mtp>,
}

impl RefModel {
    /// Opens a checkpoint directory, checks every tensor against `params.json`
    /// ([`ModelWeights::bind`]) and decodes the dense weights. Routed experts are decoded on
    /// first use.
    pub fn load(dir: impl AsRef<std::path::Path>, mode: WeightMode) -> Result<Self> {
        let checkpoint = MistralCheckpoint::open(dir)?;
        let desc = ModelDesc::from_params(checkpoint.params())?;
        let weights = ModelWeights::bind(&checkpoint, &desc)?;
        let phi = desc.max_forget;
        let mut blocks = Vec::with_capacity(weights.blocks.len());
        for block in &weights.blocks {
            let tensor_index = desc.sublayers[block.mixer_position].tensor_index;
            let mixer = match &block.mixer {
                MixerWeights::Gdp(w) => Mixer::Gdp(Gdp::load(w, mode)?),
                MixerWeights::Attention(w) => Mixer::Attention(Attn::load(w, desc.attn, mode)?),
            };
            let ffn = match &block.ffn {
                None => None,
                Some((position, conn, ffn)) => {
                    let ffn = match ffn {
                        FfnWeights::Dense(w) => Ffn::Dense(Dense {
                            w1: mat(&w.w1, mode)?,
                            w2: mat(&w.w2, mode)?,
                        }),
                        FfnWeights::Moe(w) => {
                            Ffn::Moe(Moe::load(w, Stack::Main, tensor_index, mode)?)
                        }
                    };
                    Some((*position, Conn::load(conn, phi, mode)?, ffn))
                }
            };
            blocks.push(Block {
                mixer_position: block.mixer_position,
                mixer_conn: Conn::load(&block.mixer_connection, phi, mode)?,
                mixer,
                ffn,
            });
        }
        let mtp = match (&weights.mtp, &desc.mtp) {
            (Some(w), Some(mtp)) => Some(Mtp {
                linear: mat(&w.linear, mode)?,
                norm: decode(&w.norm, mode)?,
                norm_e: decode(&w.norm_e, mode)?,
                norm_h: decode(&w.norm_h, mode)?,
                attention_norm: decode(&w.attention_norm, mode)?,
                ffn_norm: decode(&w.ffn_norm, mode)?,
                attn: Attn::load(&w.attn, mtp.attn, mode)?,
                moe: Moe::load(&w.moe, Stack::Mtp, 0, mode)?,
            }),
            _ => None,
        };
        let embedding = mat(&weights.embedding, mode)?;
        let output = mat(&weights.output, mode)?;
        let final_norm = decode(&weights.final_norm, mode)?;
        let readout = decode(&weights.readout_logit, mode)?
            .into_iter()
            .map(sigmoid)
            .collect();
        drop(weights);
        Ok(RefModel {
            desc,
            mode,
            embedding,
            output,
            final_norm,
            readout,
            blocks,
            mtp,
            checkpoint,
        })
    }

    /// The model description.
    pub fn desc(&self) -> &ModelDesc {
        &self.desc
    }

    /// The weight reading this model was loaded with.
    pub fn mode(&self) -> WeightMode {
        self.mode
    }

    /// The matrices of one routed expert, decoded on first use and kept.
    pub(crate) fn expert<'a>(&self, moe: &'a Moe, expert: usize) -> Result<&'a Expert> {
        let cell = &moe.experts[expert];
        if let Some(found) = cell.get() {
            return Ok(found);
        }
        let load = |proj| -> Result<Mat> {
            let view = self.checkpoint.weight(&TensorKey::Expert {
                stack: moe.stack,
                layer: moe.tensor_index,
                expert,
                proj,
            })?;
            mat(&view, self.mode)
        };
        let decoded = Expert {
            w1: load(ExpertProj::W1)?,
            w2: load(ExpertProj::W2)?,
        };
        Ok(cell.get_or_init(|| decoded))
    }

    /// `output.weight · h` as one plain loop on the calling thread. [`RefModel::logits`] returns
    /// the same bits; this version exists to prove that.
    pub fn logits_serial(&self, hidden: &[f32]) -> Vec<f32> {
        self.output.mul(hidden)
    }

    /// `output.weight · h`, one logit per vocabulary entry.
    ///
    /// The rows of the output matrix are independent, so they are split over the available
    /// cores; every logit is the same left-to-right sum as on one thread.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.output.rows];
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let chunk = self.output.rows.div_ceil(threads).max(1);
        let cols = self.output.cols;
        std::thread::scope(|scope| {
            for (index, part) in out.chunks_mut(chunk).enumerate() {
                let weights = &self.output.data[index * chunk * cols..];
                scope.spawn(move || {
                    for (value, row) in part.iter_mut().zip(weights.chunks_exact(cols)) {
                        *value = crate::math::dot(row, hidden);
                    }
                });
            }
        });
        out
    }
}
