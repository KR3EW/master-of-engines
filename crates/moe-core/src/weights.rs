//! The tensors of a checkpoint bound to their roles.
//!
//! [`ModelWeights::bind`] looks up every tensor the forward pass reads and compares its shape
//! and storage format with what the model description implies. It returns an error for the
//! first tensor that is missing or does not fit, so a backend never starts computing with a
//! checkpoint that does not match its `params.json`. The bound values are zero-copy views
//! ([`WeightView`]); decoding or uploading them is the backend's business.

use moe_format::mistral::{ExpertProj, LayerPart, Stack};
use moe_format::{MistralCheckpoint, TensorKey, WeightFormat, WeightView};

use crate::desc::{AttnDesc, ModelDesc, SublayerKind};
use crate::error::{Error, Result};

/// The three stream gates of a sublayer plus the gain of its input norm (wide residual
/// streams).
pub struct Connection<'a> {
    /// RMSNorm gain applied to the stream read, `(d)`.
    pub norm: WeightView<'a>,
    /// Read logits, `(S)`.
    pub read_logit: WeightView<'a>,
    /// Write logits, `(S)`.
    pub write_logit: WeightView<'a>,
    /// Retention logits, `(S)`.
    pub retention_logit: WeightView<'a>,
}

/// Tensors of a GDP mixer (Gated DeltaProduct).
pub struct GdpWeights<'a> {
    /// `wq` `[H·Dk, d]`.
    pub wq: WeightView<'a>,
    /// `wk` `[H·J·Dk, d]`.
    pub wk: WeightView<'a>,
    /// `wv` `[H·J·Dv, d]`.
    pub wv: WeightView<'a>,
    /// `wo_gate` `[H·Dv, d]`.
    pub wo_gate: WeightView<'a>,
    /// `w_decay` `[H, d]`.
    pub w_decay: WeightView<'a>,
    /// `w_beta` `[H·J, d]`.
    pub w_beta: WeightView<'a>,
    /// `q_conv1d` `[H·Dk, K]`.
    pub conv_q: WeightView<'a>,
    /// `k_conv1d` `[H·J·Dk, K]`.
    pub conv_k: WeightView<'a>,
    /// `v_conv1d` `[H·J·Dv, K]`.
    pub conv_v: WeightView<'a>,
    /// `decay.A_log` `(H)`.
    pub a_log: WeightView<'a>,
    /// `decay.dt_bias` `(H)`.
    pub dt_bias: WeightView<'a>,
    /// `o_norm` `(H·Dv)`.
    pub o_norm: WeightView<'a>,
    /// `wo` `[d, H·Dv]`.
    pub wo: WeightView<'a>,
}

/// Tensors of a sparse attention mixer with its indexer.
pub struct AttnWeights<'a> {
    /// `wq` `[A·Da, d]`.
    pub wq: WeightView<'a>,
    /// `wk` `[Da, d]`.
    pub wk: WeightView<'a>,
    /// `wv` `[Da, d]`.
    pub wv: WeightView<'a>,
    /// `wo` `[d, A·Da]`.
    pub wo: WeightView<'a>,
    /// `indexer.q_input_norm.weight` `(d)`.
    pub q_norm_weight: WeightView<'a>,
    /// `indexer.q_input_norm.bias` `(d)`.
    pub q_norm_bias: WeightView<'a>,
    /// `indexer.wq_b` `[I·Di, d]`.
    pub indexer_wq: WeightView<'a>,
    /// `indexer.wk` `[Di, d]`.
    pub indexer_wk: WeightView<'a>,
    /// `indexer.k_norm.weight` `(Di)`.
    pub k_norm_weight: WeightView<'a>,
    /// `indexer.k_norm.bias` `(Di)`.
    pub k_norm_bias: WeightView<'a>,
    /// `indexer.weights_proj` `[I, d]`.
    pub weights_proj: WeightView<'a>,
}

/// Tensors of a dense feed-forward.
pub struct DenseWeights<'a> {
    /// `ffn.ffn.w1` `[F, d]`.
    pub w1: WeightView<'a>,
    /// `ffn.ffn.w2` `[d, F]`.
    pub w2: WeightView<'a>,
}

/// Tensors of a latent shortcut mixture of experts.
pub struct MoeWeights<'a> {
    /// `shortcut_moe_reader.read_logit` `(S)`; absent in the MTP block.
    pub shortcut_read_logit: Option<WeightView<'a>>,
    /// `shortcut_moe_pre_norm.weight` `(d)`.
    pub shortcut_norm: WeightView<'a>,
    /// `gate` `[E, d]`.
    pub gate: WeightView<'a>,
    /// `router_biases` `(E)`.
    pub router_bias: WeightView<'a>,
    /// `routed_expert_down_proj` `[L, d]`.
    pub down: WeightView<'a>,
    /// `routed_expert_norm` `(L)`.
    pub norm: WeightView<'a>,
    /// `routed_expert_up_proj` `[d, L]`.
    pub up: WeightView<'a>,
    /// `shared_experts.w1` `[n·M, d]`.
    pub shared_w1: WeightView<'a>,
    /// `shared_experts.w2` `[d, n·M]`.
    pub shared_w2: WeightView<'a>,
    /// `experts.e.w1` `[M, L]` for every expert (packed MXFP4).
    pub expert_w1: Vec<WeightView<'a>>,
    /// `experts.e.w2` `[L, M]` for every expert (packed MXFP4).
    pub expert_w2: Vec<WeightView<'a>>,
}

/// The mixer of a block.
// A model has a few dozen of these; boxing would only add an indirection.
#[allow(clippy::large_enum_variant)]
pub enum MixerWeights<'a> {
    /// GDP mixer.
    Gdp(GdpWeights<'a>),
    /// Sparse attention.
    Attention(AttnWeights<'a>),
}

/// The feed-forward of a block.
#[allow(clippy::large_enum_variant)]
pub enum FfnWeights<'a> {
    /// Dense feed-forward.
    Dense(DenseWeights<'a>),
    /// Mixture of experts.
    Moe(MoeWeights<'a>),
}

/// All tensors of one block.
pub struct BlockWeights<'a> {
    /// Pattern position of the mixer.
    pub mixer_position: usize,
    /// Stream connection of the mixer.
    pub mixer_connection: Connection<'a>,
    /// The mixer.
    pub mixer: MixerWeights<'a>,
    /// Pattern position, stream connection and tensors of the feed-forward, if any.
    pub ffn: Option<(usize, Connection<'a>, FfnWeights<'a>)>,
}

/// Tensors of the MTP draft block (multi-token prediction).
pub struct MtpWeights<'a> {
    /// `mtp_linear` `[d, 2d]`.
    pub linear: WeightView<'a>,
    /// `mtp_norm` `(d)`.
    pub norm: WeightView<'a>,
    /// `mtp_norm_e` `(d)`.
    pub norm_e: WeightView<'a>,
    /// `mtp_norm_h` `(d)`.
    pub norm_h: WeightView<'a>,
    /// `mtp_layers.0.attention_norm` `(d)`.
    pub attention_norm: WeightView<'a>,
    /// `mtp_layers.0.ffn_norm` `(d)`.
    pub ffn_norm: WeightView<'a>,
    /// The block's attention.
    pub attn: AttnWeights<'a>,
    /// The block's MoE.
    pub moe: MoeWeights<'a>,
}

/// Every tensor of the text path, bound and checked.
pub struct ModelWeights<'a> {
    /// `tok_embeddings` `[V, d]`.
    pub embedding: WeightView<'a>,
    /// `output` `[V, d]`.
    pub output: WeightView<'a>,
    /// `norm` `(d)`.
    pub final_norm: WeightView<'a>,
    /// `wide_residual_readout.read_logit` `(S)`.
    pub readout_logit: WeightView<'a>,
    /// The blocks in order.
    pub blocks: Vec<BlockWeights<'a>>,
    /// The MTP block, if the model has one.
    pub mtp: Option<MtpWeights<'a>>,
}

/// Looks tensors up and checks them.
struct Binder<'a> {
    checkpoint: &'a MistralCheckpoint,
}

impl<'a> Binder<'a> {
    /// A float tensor (BF16, BF16 on an FP8 grid, F32 or F16) of the given shape.
    fn float(&self, key: TensorKey, shape: &[usize]) -> Result<WeightView<'a>> {
        let view = self.checkpoint.weight(&key)?;
        check_shape(&view, shape)?;
        match view.format() {
            WeightFormat::Bf16
            | WeightFormat::Bf16Fp8Grid { .. }
            | WeightFormat::F32
            | WeightFormat::F16 => Ok(view),
            other => Err(Error::Storage {
                name: view.name().to_string(),
                message: format!("stored as {}, expected a float format", other.label()),
            }),
        }
    }

    /// A routed expert matrix: packed MXFP4 of the given logical shape.
    fn expert(&self, key: TensorKey, shape: &[usize]) -> Result<WeightView<'a>> {
        let view = self.checkpoint.weight(&key)?;
        check_shape(&view, shape)?;
        match view.format() {
            WeightFormat::Mxfp4 => Ok(view),
            other => Err(Error::Storage {
                name: view.name().to_string(),
                message: format!("stored as {}, expected packed MXFP4", other.label()),
            }),
        }
    }

    fn layer(
        &self,
        stack: Stack,
        index: usize,
        part: LayerPart,
        shape: &[usize],
    ) -> Result<WeightView<'a>> {
        self.float(TensorKey::Layer { stack, index, part }, shape)
    }

    fn connection(
        &self,
        index: usize,
        streams: usize,
        dim: usize,
        parts: [LayerPart; 4],
    ) -> Result<Connection<'a>> {
        let stack = Stack::Main;
        Ok(Connection {
            norm: self.layer(stack, index, parts[0], &[dim])?,
            read_logit: self.layer(stack, index, parts[1], &[streams])?,
            write_logit: self.layer(stack, index, parts[2], &[streams])?,
            retention_logit: self.layer(stack, index, parts[3], &[streams])?,
        })
    }

    fn gdp(&self, index: usize, desc: &ModelDesc) -> Result<GdpWeights<'a>> {
        let g = &desc.gdp;
        let d = desc.dim;
        let s = Stack::Main;
        let flat = g.heads * g.value_dim;
        Ok(GdpWeights {
            wq: self.layer(s, index, LayerPart::MixerWq, &[g.q_len(), d])?,
            wk: self.layer(s, index, LayerPart::MixerWk, &[g.k_len(), d])?,
            wv: self.layer(s, index, LayerPart::MixerWv, &[g.v_len(), d])?,
            wo_gate: self.layer(s, index, LayerPart::GdpOutputGate, &[flat, d])?,
            w_decay: self.layer(s, index, LayerPart::GdpDecayProj, &[g.heads, d])?,
            w_beta: self.layer(
                s,
                index,
                LayerPart::GdpBetaProj,
                &[g.heads * g.householder, d],
            )?,
            conv_q: self.layer(s, index, LayerPart::GdpConvQ, &[g.q_len(), g.kernel])?,
            conv_k: self.layer(s, index, LayerPart::GdpConvK, &[g.k_len(), g.kernel])?,
            conv_v: self.layer(s, index, LayerPart::GdpConvV, &[g.v_len(), g.kernel])?,
            a_log: self.layer(s, index, LayerPart::GdpDecayALog, &[g.heads])?,
            dt_bias: self.layer(s, index, LayerPart::GdpDecayDtBias, &[g.heads])?,
            o_norm: self.layer(s, index, LayerPart::GdpOutputNorm, &[flat])?,
            wo: self.layer(s, index, LayerPart::MixerWo, &[d, flat])?,
        })
    }

    fn attention(
        &self,
        stack: Stack,
        index: usize,
        a: &AttnDesc,
        d: usize,
    ) -> Result<AttnWeights<'a>> {
        let q = a.heads * a.head_dim;
        let iq = a.indexer_heads * a.indexer_dim;
        let di = a.indexer_dim;
        Ok(AttnWeights {
            wq: self.layer(stack, index, LayerPart::MixerWq, &[q, d])?,
            wk: self.layer(stack, index, LayerPart::MixerWk, &[a.head_dim, d])?,
            wv: self.layer(stack, index, LayerPart::MixerWv, &[a.head_dim, d])?,
            wo: self.layer(stack, index, LayerPart::MixerWo, &[d, q])?,
            q_norm_weight: self.layer(stack, index, LayerPart::IndexerQNormWeight, &[d])?,
            q_norm_bias: self.layer(stack, index, LayerPart::IndexerQNormBias, &[d])?,
            indexer_wq: self.layer(stack, index, LayerPart::IndexerWqB, &[iq, d])?,
            indexer_wk: self.layer(stack, index, LayerPart::IndexerWk, &[di, d])?,
            k_norm_weight: self.layer(stack, index, LayerPart::IndexerKNormWeight, &[di])?,
            k_norm_bias: self.layer(stack, index, LayerPart::IndexerKNormBias, &[di])?,
            weights_proj: self.layer(
                stack,
                index,
                LayerPart::IndexerWeightsProj,
                &[a.indexer_heads, d],
            )?,
        })
    }

    fn moe(&self, stack: Stack, index: usize, desc: &ModelDesc) -> Result<MoeWeights<'a>> {
        let m = &desc.moe;
        let d = desc.dim;
        let shortcut_read_logit = match stack {
            Stack::Main => Some(self.layer(
                stack,
                index,
                LayerPart::MoeShortcutReadLogit,
                &[desc.streams],
            )?),
            Stack::Mtp => None,
        };
        let mut expert_w1 = Vec::with_capacity(m.experts);
        let mut expert_w2 = Vec::with_capacity(m.experts);
        for expert in 0..m.experts {
            let key = |proj| TensorKey::Expert {
                stack,
                layer: index,
                expert,
                proj,
            };
            expert_w1.push(self.expert(key(ExpertProj::W1), &[m.hidden, m.latent])?);
            expert_w2.push(self.expert(key(ExpertProj::W2), &[m.latent, m.hidden])?);
        }
        Ok(MoeWeights {
            shortcut_read_logit,
            shortcut_norm: self.layer(stack, index, LayerPart::MoeShortcutNorm, &[d])?,
            gate: self.layer(stack, index, LayerPart::RouterGate, &[m.experts, d])?,
            router_bias: self.layer(stack, index, LayerPart::RouterBias, &[m.experts])?,
            down: self.layer(stack, index, LayerPart::ExpertDownProj, &[m.latent, d])?,
            norm: self.layer(stack, index, LayerPart::ExpertNorm, &[m.latent])?,
            up: self.layer(stack, index, LayerPart::ExpertUpProj, &[d, m.latent])?,
            shared_w1: self.layer(
                stack,
                index,
                LayerPart::SharedExpertW1,
                &[m.shared_hidden, d],
            )?,
            shared_w2: self.layer(
                stack,
                index,
                LayerPart::SharedExpertW2,
                &[d, m.shared_hidden],
            )?,
            expert_w1,
            expert_w2,
        })
    }
}

fn check_shape(view: &WeightView<'_>, expected: &[usize]) -> Result<()> {
    if view.shape() == expected {
        Ok(())
    } else {
        Err(Error::Shape {
            name: view.name().to_string(),
            expected: expected.to_vec(),
            found: view.shape().to_vec(),
        })
    }
}

const MIXER_CONNECTION: [LayerPart; 4] = [
    LayerPart::MixerNorm,
    LayerPart::MixerReadLogit,
    LayerPart::MixerWriteLogit,
    LayerPart::MixerRetentionLogit,
];
const FFN_CONNECTION: [LayerPart; 4] = [
    LayerPart::FfnNorm,
    LayerPart::FfnReadLogit,
    LayerPart::FfnWriteLogit,
    LayerPart::FfnRetentionLogit,
];

impl<'a> ModelWeights<'a> {
    /// Binds every tensor of the text path (and of the MTP block, if `desc.mtp` is set).
    ///
    /// Fails on the first tensor that is missing, has another shape than `desc` implies or is
    /// stored in a format its role does not allow. Nothing is decoded.
    pub fn bind(checkpoint: &'a MistralCheckpoint, desc: &ModelDesc) -> Result<Self> {
        let b = Binder { checkpoint };
        let d = desc.dim;
        let s = desc.streams;
        let mut blocks = Vec::with_capacity(desc.blocks.len());
        for block in &desc.blocks {
            let mixer = &desc.sublayers[block.mixer];
            let p = mixer.tensor_index;
            let mixer_weights = match mixer.kind {
                SublayerKind::Gdp => MixerWeights::Gdp(b.gdp(p, desc)?),
                _ => MixerWeights::Attention(b.attention(Stack::Main, p, &desc.attn, d)?),
            };
            let ffn = match block.ffn {
                None => None,
                Some(position) => {
                    let ffn = &desc.sublayers[position];
                    let q = ffn.tensor_index;
                    let weights = match ffn.kind {
                        SublayerKind::Dense => FfnWeights::Dense(DenseWeights {
                            w1: b.layer(
                                Stack::Main,
                                q,
                                LayerPart::DenseFfnW1,
                                &[desc.dense_hidden, d],
                            )?,
                            w2: b.layer(
                                Stack::Main,
                                q,
                                LayerPart::DenseFfnW2,
                                &[d, desc.dense_hidden],
                            )?,
                        }),
                        _ => FfnWeights::Moe(b.moe(Stack::Main, q, desc)?),
                    };
                    Some((position, b.connection(q, s, d, FFN_CONNECTION)?, weights))
                }
            };
            blocks.push(BlockWeights {
                mixer_position: block.mixer,
                mixer_connection: b.connection(p, s, d, MIXER_CONNECTION)?,
                mixer: mixer_weights,
                ffn,
            });
        }
        let mtp = match &desc.mtp {
            None => None,
            Some(mtp) => Some(MtpWeights {
                linear: b.float(TensorKey::MtpLinear, &[d, 2 * d])?,
                norm: b.float(TensorKey::MtpNorm, &[d])?,
                norm_e: b.float(TensorKey::MtpNormE, &[d])?,
                norm_h: b.float(TensorKey::MtpNormH, &[d])?,
                attention_norm: b.layer(Stack::Mtp, 0, LayerPart::MixerNorm, &[d])?,
                ffn_norm: b.layer(Stack::Mtp, 0, LayerPart::FfnNorm, &[d])?,
                attn: b.attention(Stack::Mtp, 0, &mtp.attn, d)?,
                moe: b.moe(Stack::Mtp, 0, desc)?,
            }),
        };
        Ok(ModelWeights {
            embedding: b.float(TensorKey::TokenEmbedding, &[desc.vocab, d])?,
            output: b.float(TensorKey::OutputHead, &[desc.vocab, d])?,
            final_norm: b.float(TensorKey::FinalNorm, &[d])?,
            readout_logit: b.float(TensorKey::ReadoutLogit, &[s])?,
            blocks,
            mtp,
        })
    }
}
