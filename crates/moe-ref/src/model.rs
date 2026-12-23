//! The weights of a checkpoint decoded to `f32`, in the reading chosen by [`WeightMode`].

use std::collections::BTreeMap;

use moe_core::desc::{AttnDesc, ModelDesc};
use moe_core::weights::{
    AttnWeights, Connection, FfnWeights, GdpWeights, MixerWeights, ModelWeights, MoeWeights,
};
use moe_core::{PICTURE_TOKENS, TokenId};
use moe_format::mistral::{ExpertProj, Stack};
use moe_format::numeric::fp8;
use moe_format::{MistralCheckpoint, TensorKey, WeightFormat, WeightView};

use moe_pack::{PackCache, PackFormat, Recipe, ScaleSearch};

use crate::error::{Error, Result};
use crate::math::{Mat, Mxfp4Mat, Par, sigmoid};

/// Which reading of the linear weights with a `qscale_weight` sidecar is used.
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

/// Where the dense weights of a [`RefModel`] come from. The routed experts are always the
/// MXFP4 values of the checkpoint.
#[derive(Clone, Copy, Debug)]
pub enum WeightSource<'a> {
    /// The checkpoint itself, in one of its two readings.
    Checkpoint(WeightMode),
    /// The checkpoint seen through a precision recipe of `moe-pack`: every tensor is packed in
    /// memory into the format the recipe assigns and decoded again. Recipe `exact` gives the
    /// same weights as [`WeightMode::Fp8`], bit for bit.
    Recipe(&'a Recipe),
    /// A pack cache built from this checkpoint. Tensors the cache does not hold are read from
    /// the checkpoint in the normative reading. The caller is responsible for the cache
    /// belonging to the checkpoint ([`PackCache::check_key`]).
    Cache(&'a PackCache),
}

impl WeightSource<'_> {
    /// Short description for reports: `fp8`, `bf16`, `recipe:<name>`, `cache:<name>`.
    pub fn label(&self) -> String {
        match self {
            WeightSource::Checkpoint(mode) => mode.name().to_string(),
            WeightSource::Recipe(recipe) => format!("recipe:{}", recipe.name),
            WeightSource::Cache(cache) => format!("cache:{}", cache.recipe().name),
        }
    }
}

/// Checkpoint and weight source while a model is loaded.
#[derive(Clone, Copy)]
struct Loader<'a> {
    checkpoint: &'a MistralCheckpoint,
    source: WeightSource<'a>,
}

/// Decodes a float tensor as the weight source defines it. In mode `Fp8` a tensor with block
/// scales is rounded to its grid: `e4m3(clamp(W / s, ±448)) · s`, ties to the even mantissa.
fn decode(view: &WeightView<'_>, src: Loader<'_>) -> Result<Vec<f32>> {
    match src.source {
        WeightSource::Checkpoint(mode) => {
            let mut values = view.decode_f32()?;
            if mode == WeightMode::Fp8
                && let WeightFormat::Bf16Fp8Grid { block } = view.format()
                && let Some(scales) = view.scales()
            {
                let scales = scales.decode_f32();
                let codes =
                    fp8::encode_blocks(&values, &scales, block).map_err(moe_format::Error::from)?;
                fp8::decode_blocks(&codes, &scales, block, &mut values)
                    .map_err(moe_format::Error::from)?;
            }
            Ok(values)
        }
        WeightSource::Recipe(recipe) => {
            let format = moe_pack::recipe_format(src.checkpoint, recipe, view);
            Ok(moe_pack::effective_weights(
                view,
                format,
                recipe.scale_search,
            )?)
        }
        WeightSource::Cache(cache) => match cache.tensor(view.name()) {
            Some(packed) => {
                if packed.shape() != view.shape() {
                    return Err(Error::Weights(format!(
                        "`{}` has shape {:?} in the pack cache and {:?} in the checkpoint",
                        view.name(),
                        packed.shape(),
                        view.shape()
                    )));
                }
                Ok(packed.decode_f32()?)
            }
            None => Ok(moe_pack::effective_weights(
                view,
                PackFormat::Keep,
                ScaleSearch::default(),
            )?),
        },
    }
}

fn mat(view: &WeightView<'_>, src: Loader<'_>) -> Result<Mat> {
    let shape = view.shape();
    Ok(Mat::new(shape[0], shape[1], decode(view, src)?))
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
    fn load(c: &Connection<'_>, max_forget: f32, src: Loader<'_>) -> Result<Self> {
        Ok(Conn {
            norm: decode(&c.norm, src)?,
            read: decode(&c.read_logit, src)?
                .into_iter()
                .map(sigmoid)
                .collect(),
            write: decode(&c.write_logit, src)?
                .into_iter()
                .map(|w| 2.0 * sigmoid(w))
                .collect(),
            keep: decode(&c.retention_logit, src)?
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
    fn load(w: &GdpWeights<'_>, src: Loader<'_>) -> Result<Self> {
        let kernel = w.conv_q.shape()[1];
        let mut conv = decode(&w.conv_q, src)?;
        conv.extend(decode(&w.conv_k, src)?);
        conv.extend(decode(&w.conv_v, src)?);
        Ok(Gdp {
            wq: mat(&w.wq, src)?,
            wk: mat(&w.wk, src)?,
            wv: mat(&w.wv, src)?,
            wo_gate: mat(&w.wo_gate, src)?,
            w_decay: mat(&w.w_decay, src)?,
            w_beta: mat(&w.w_beta, src)?,
            conv: Mat::new(conv.len() / kernel, kernel, conv),
            a_log: decode(&w.a_log, src)?,
            dt_bias: decode(&w.dt_bias, src)?,
            o_norm: decode(&w.o_norm, src)?,
            wo: mat(&w.wo, src)?,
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
    fn load(w: &AttnWeights<'_>, desc: AttnDesc, src: Loader<'_>) -> Result<Self> {
        Ok(Attn {
            desc,
            wq: mat(&w.wq, src)?,
            wk: mat(&w.wk, src)?,
            wv: mat(&w.wv, src)?,
            wo: mat(&w.wo, src)?,
            q_norm_weight: decode(&w.q_norm_weight, src)?,
            q_norm_bias: decode(&w.q_norm_bias, src)?,
            indexer_wq: mat(&w.indexer_wq, src)?,
            indexer_wk: mat(&w.indexer_wk, src)?,
            k_norm_weight: decode(&w.k_norm_weight, src)?,
            k_norm_bias: decode(&w.k_norm_bias, src)?,
            weights_proj: mat(&w.weights_proj, src)?,
        })
    }
}

pub(crate) struct Dense {
    pub w1: Mat,
    pub w2: Mat,
}

/// One matrix of a routed expert: the packed bytes of the checkpoint mapping, or decoded
/// values if the checkpoint stores the expert in another format.
pub(crate) enum ExpertMat<'a> {
    Packed(Mxfp4Mat<'a>),
    Dense(Mat),
}

impl ExpertMat<'_> {
    /// The product `W x`; the same bits whichever variant holds the matrix.
    pub fn mul_par(&self, x: &[f32], par: Par) -> Vec<f32> {
        match self {
            ExpertMat::Packed(mat) => mat.mul_par(x, par),
            ExpertMat::Dense(mat) => mat.mul_par(x, par),
        }
    }
}

/// The two matrices of one routed expert, exact MXFP4 values.
pub(crate) struct Expert<'a> {
    pub w1: ExpertMat<'a>,
    pub w2: ExpertMat<'a>,
}

/// The token embedding table.
pub(crate) enum Embedding {
    /// Rows are decoded from the checkpoint mapping when a token needs one. The table of the
    /// real model is 1.6 GB of which a conversation touches a few rows.
    Mapped {
        name: String,
        rows: usize,
        cols: usize,
    },
    /// Decoded values, for a weight source that changes the table.
    Decoded(Mat),
}

impl Embedding {
    pub fn rows(&self) -> usize {
        match self {
            Embedding::Mapped { rows, .. } => *rows,
            Embedding::Decoded(mat) => mat.rows,
        }
    }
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
    /// Where the experts live in the checkpoint. They are never copied: the real model has
    /// 512 experts of 25 MB (as `f32`) per MoE sublayer, and a token uses ten of them. The
    /// forward pass computes with the packed MXFP4 bytes of the file mapping.
    stack: Stack,
    tensor_index: usize,
}

impl Moe {
    fn load(
        w: &MoeWeights<'_>,
        stack: Stack,
        tensor_index: usize,
        src: Loader<'_>,
    ) -> Result<Self> {
        let shortcut_read = match &w.shortcut_read_logit {
            Some(view) => Some(decode(view, src)?.into_iter().map(sigmoid).collect()),
            None => None,
        };
        Ok(Moe {
            shortcut_read,
            shortcut_norm: decode(&w.shortcut_norm, src)?,
            gate: mat(&w.gate, src)?,
            router_bias: decode(&w.router_bias, src)?,
            down: mat(&w.down, src)?,
            norm: decode(&w.norm, src)?,
            up: mat(&w.up, src)?,
            shared_w1: mat(&w.shared_w1, src)?,
            shared_w2: mat(&w.shared_w2, src)?,
            stack,
            tensor_index,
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
    weights_label: String,
    par: Par,
    pub(crate) embedding: Embedding,
    pub(crate) output: Mat,
    pub(crate) final_norm: Vec<f32>,
    pub(crate) readout: Vec<f32>,
    pub(crate) blocks: Vec<Block>,
    pub(crate) mtp: Option<Mtp>,
    /// Input vectors of pictures by the number of their first place.
    pub(crate) pictures: BTreeMap<TokenId, Vec<f32>>,
}

impl RefModel {
    /// Opens a checkpoint directory, checks every tensor against `params.json`
    /// ([`ModelWeights::bind`]) and decodes the dense weights. Routed experts and the embedding
    /// table stay in the file mapping.
    pub fn load(dir: impl AsRef<std::path::Path>, mode: WeightMode) -> Result<Self> {
        Self::load_from(dir, WeightSource::Checkpoint(mode))
    }

    /// Like [`RefModel::load`], with the dense weights taken from `source`: the checkpoint in
    /// one of its readings, a precision recipe applied in memory, or a pack cache. Everything
    /// after the weights is the same computation.
    pub fn load_from(dir: impl AsRef<std::path::Path>, source: WeightSource<'_>) -> Result<Self> {
        let mode = match source {
            WeightSource::Checkpoint(mode) => mode,
            WeightSource::Recipe(_) | WeightSource::Cache(_) => WeightMode::Fp8,
        };
        let weights_label = source.label();
        let checkpoint = MistralCheckpoint::open(dir)?;
        let desc = ModelDesc::from_params(checkpoint.params())?;
        let weights = ModelWeights::bind(&checkpoint, &desc)?;
        let src = Loader {
            checkpoint: &checkpoint,
            source,
        };
        let phi = desc.max_forget;
        let mut blocks = Vec::with_capacity(weights.blocks.len());
        for block in &weights.blocks {
            let tensor_index = desc.sublayers[block.mixer_position].tensor_index;
            let mixer = match &block.mixer {
                MixerWeights::Gdp(w) => Mixer::Gdp(Gdp::load(w, src)?),
                MixerWeights::Attention(w) => Mixer::Attention(Attn::load(w, desc.attn, src)?),
            };
            let ffn = match &block.ffn {
                None => None,
                Some((position, conn, ffn)) => {
                    let ffn = match ffn {
                        FfnWeights::Dense(w) => Ffn::Dense(Dense {
                            w1: mat(&w.w1, src)?,
                            w2: mat(&w.w2, src)?,
                        }),
                        FfnWeights::Moe(w) => {
                            Ffn::Moe(Moe::load(w, Stack::Main, tensor_index, src)?)
                        }
                    };
                    Some((*position, Conn::load(conn, phi, src)?, ffn))
                }
            };
            blocks.push(Block {
                mixer_position: block.mixer_position,
                mixer_conn: Conn::load(&block.mixer_connection, phi, src)?,
                mixer,
                ffn,
            });
        }
        let mtp = match (&weights.mtp, &desc.mtp) {
            (Some(w), Some(mtp)) => Some(Mtp {
                linear: mat(&w.linear, src)?,
                norm: decode(&w.norm, src)?,
                norm_e: decode(&w.norm_e, src)?,
                norm_h: decode(&w.norm_h, src)?,
                attention_norm: decode(&w.attention_norm, src)?,
                ffn_norm: decode(&w.ffn_norm, src)?,
                attn: Attn::load(&w.attn, mtp.attn, src)?,
                moe: Moe::load(&w.moe, Stack::Mtp, 0, src)?,
            }),
            _ => None,
        };
        // The table stays in the mapping if the source leaves it as stored.
        let view = &weights.embedding;
        let stored_plain = matches!(
            view.format(),
            WeightFormat::Bf16 | WeightFormat::F32 | WeightFormat::F16
        );
        let unchanged = match source {
            WeightSource::Checkpoint(_) => true,
            WeightSource::Recipe(recipe) => {
                moe_pack::recipe_format(&checkpoint, recipe, view) == PackFormat::Keep
            }
            WeightSource::Cache(cache) => cache.tensor(view.name()).is_none(),
        };
        let embedding = if stored_plain && unchanged {
            Embedding::Mapped {
                name: view.name().to_string(),
                rows: view.shape()[0],
                cols: view.shape()[1],
            }
        } else {
            Embedding::Decoded(mat(view, src)?)
        };
        let output = mat(&weights.output, src)?;
        let final_norm = decode(&weights.final_norm, src)?;
        let readout = decode(&weights.readout_logit, src)?
            .into_iter()
            .map(sigmoid)
            .collect();
        drop(weights);
        Ok(RefModel {
            desc,
            mode,
            weights_label,
            par: Par::default(),
            embedding,
            output,
            final_norm,
            readout,
            blocks,
            mtp,
            pictures: BTreeMap::new(),
            checkpoint,
        })
    }

    /// The model description.
    pub fn desc(&self) -> &ModelDesc {
        &self.desc
    }

    /// The weight reading this model was loaded with. A recipe or a pack cache counts as
    /// [`WeightMode::Fp8`]: their target is the normative weight.
    pub fn mode(&self) -> WeightMode {
        self.mode
    }

    /// Where the dense weights came from ([`WeightSource::label`]).
    pub fn weights_label(&self) -> &str {
        &self.weights_label
    }

    /// How matrix products are spread over threads. The default splits large products; no
    /// setting changes a result.
    pub fn par(&self) -> Par {
        self.par
    }

    /// Sets how matrix products are spread over threads.
    pub fn set_par(&mut self, par: Par) {
        self.par = par;
    }

    /// Bytes of decoded weights this model holds on the heap (`f32` values of the dense
    /// trunk, the output matrix and the small tensors). Experts and a mapped embedding table
    /// are not included: they stay in the file mapping.
    pub fn heap_weight_bytes(&self) -> u64 {
        fn mat(m: &Mat) -> u64 {
            m.data.len() as u64 * 4
        }
        fn attn(a: &Attn) -> u64 {
            mat(&a.wq)
                + mat(&a.wk)
                + mat(&a.wv)
                + mat(&a.wo)
                + mat(&a.indexer_wq)
                + mat(&a.indexer_wk)
                + mat(&a.weights_proj)
        }
        fn moe(m: &Moe) -> u64 {
            mat(&m.gate) + mat(&m.down) + mat(&m.up) + mat(&m.shared_w1) + mat(&m.shared_w2)
        }
        let mut total = mat(&self.output);
        if let Embedding::Decoded(table) = &self.embedding {
            total += mat(table);
        }
        for block in &self.blocks {
            total += match &block.mixer {
                Mixer::Gdp(g) => {
                    mat(&g.wq)
                        + mat(&g.wk)
                        + mat(&g.wv)
                        + mat(&g.wo_gate)
                        + mat(&g.w_decay)
                        + mat(&g.w_beta)
                        + mat(&g.conv)
                        + mat(&g.wo)
                }
                Mixer::Attention(a) => attn(a),
            };
            total += match &block.ffn {
                Some((_, _, Ffn::Dense(d))) => mat(&d.w1) + mat(&d.w2),
                Some((_, _, Ffn::Moe(m))) => moe(m),
                None => 0,
            };
        }
        if let Some(mtp) = &self.mtp {
            total += mat(&mtp.linear) + attn(&mtp.attn) + moe(&mtp.moe);
        }
        total
    }

    /// The checkpoint the model was loaded from.
    pub fn checkpoint(&self) -> &MistralCheckpoint {
        &self.checkpoint
    }

    /// The input vector of a token: its embedding, or for a place in a picture the vector kept
    /// for it.
    pub(crate) fn embedding_row(&self, token: TokenId) -> Result<Vec<f32>> {
        let vocab = self.embedding.rows();
        if token >= PICTURE_TOKENS {
            let d = self.desc.dim;
            return self
                .pictures
                .range(..=token)
                .next_back()
                .and_then(|(first, rows)| rows.chunks_exact(d).nth((token - first) as usize))
                .map(<[f32]>::to_vec)
                .ok_or(Error::TokenOutOfRange { token, vocab });
        }
        if token as usize >= vocab {
            return Err(Error::TokenOutOfRange { token, vocab });
        }
        match &self.embedding {
            Embedding::Decoded(table) => Ok(table.row(token as usize).to_vec()),
            Embedding::Mapped { name, cols, .. } => {
                let view = self.checkpoint.weight_by_name(name)?;
                let mut row = vec![0f32; *cols];
                view.decode_rows_into(token as usize, 1, &mut row)?;
                Ok(row)
            }
        }
    }

    /// The matrices of one routed expert as views of the checkpoint mapping.
    pub(crate) fn expert(&self, moe: &Moe, expert: usize) -> Result<Expert<'_>> {
        let load = |proj| -> Result<ExpertMat<'_>> {
            let view = self.checkpoint.weight(&TensorKey::Expert {
                stack: moe.stack,
                layer: moe.tensor_index,
                expert,
                proj,
            })?;
            let shape = view.shape();
            let (rows, cols) = (shape[0], shape[1]);
            let packed = match (view.format(), view.scales()) {
                (WeightFormat::Mxfp4, Some(scales)) => {
                    Mxfp4Mat::new(rows, cols, view.raw(), scales.raw())
                }
                _ => None,
            };
            Ok(match packed {
                Some(packed) => ExpertMat::Packed(packed),
                // MXFP4 values are exact in every weight reading.
                None => ExpertMat::Dense(Mat::new(rows, cols, view.decode_f32()?)),
            })
        };
        Ok(Expert {
            w1: load(ExpertProj::W1)?,
            w2: load(ExpertProj::W2)?,
        })
    }

    /// `output.weight · h` as one plain loop on the calling thread. [`RefModel::logits`] returns
    /// the same bits; this version exists to prove that.
    pub fn logits_serial(&self, hidden: &[f32]) -> Vec<f32> {
        self.output.mul(hidden)
    }

    /// `output.weight · h`, one logit per vocabulary entry.
    ///
    /// The rows of the output matrix are independent, so they are split over the available
    /// cores ([`RefModel::par`]); every logit is the same left-to-right sum as on one thread.
    pub fn logits(&self, hidden: &[f32]) -> Vec<f32> {
        // The output head keeps `f32` inputs under every product rounding.
        self.output.mul_par(hidden, self.par.exact())
    }
}
