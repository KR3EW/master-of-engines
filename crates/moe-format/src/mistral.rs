//! The Mistral checkpoint layout: tensor names by role, and a checkpoint directory as one object.
//!
//! A checkpoint directory holds `params.json` and one or more `consolidated*.safetensors` files.
//! Tensor names follow a fixed scheme (`layer_naming_convention: "megatron"`). This module maps
//! that scheme to [`TensorKey`], so that model code can ask for "the query projection of the
//! mixer in sublayer 5" or "expert 17 of sublayer 12" instead of assembling strings.
//!
//! Sublayer numbering follows [`LayerPlan`]: `layers.<i>` carries the position of the block's
//! mixer in `hybrid_layer_pattern`; a mixture of experts shares the index of its mixer, a dense
//! feed-forward has its own index.
//!
//! Scale tensors (`….weight_scale`, `….qscale_weight`) are not keys of their own. They belong to
//! their weight and are reached through [`WeightView::scales`].

use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::catalog::Catalog;
use crate::error::Result;
use crate::params::{FfnKind, LayerPlan, MixerKind, ModelParams};
use crate::weights::{ScaleKind, WeightFormat, WeightView, weight_of_scale};

/// File name of the architecture description inside a checkpoint directory.
pub const PARAMS_FILE: &str = "params.json";

/// Which stack of blocks a tensor belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Stack {
    /// The trunk, tensor prefix `layers.`.
    Main,
    /// The multi-token prediction head, tensor prefix `mtp_layers.`.
    Mtp,
}

impl Stack {
    /// The tensor name prefix without the trailing dot.
    pub fn prefix(self) -> &'static str {
        match self {
            Stack::Main => "layers",
            Stack::Mtp => "mtp_layers",
        }
    }
}

macro_rules! layer_parts {
    ($( $(#[$doc:meta])* $variant:ident => $suffix:literal, )*) => {
        /// A tensor of one sublayer, identified by its role.
        ///
        /// The documentation of each variant gives the name suffix after `layers.<i>.`.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
        pub enum LayerPart {
            $( $(#[$doc])* $variant, )*
        }

        impl LayerPart {
            /// Every part, in declaration order.
            pub const ALL: &'static [LayerPart] = &[ $( LayerPart::$variant, )* ];

            /// The tensor name suffix after `layers.<i>.`.
            pub fn suffix(self) -> &'static str {
                match self {
                    $( LayerPart::$variant => $suffix, )*
                }
            }

            /// Inverse of [`LayerPart::suffix`].
            pub fn from_suffix(suffix: &str) -> Option<Self> {
                match suffix {
                    $( $suffix => Some(LayerPart::$variant), )*
                    _ => None,
                }
            }
        }
    };
}

layer_parts! {
    /// `attention_norm.weight`: RMS norm gain in front of the mixer.
    MixerNorm => "attention_norm.weight",
    /// `attention_connection.reader.read_logit`: read gates of the mixer, one per residual stream.
    MixerReadLogit => "attention_connection.reader.read_logit",
    /// `attention_connection.writer.write_logit`: write gates of the mixer.
    MixerWriteLogit => "attention_connection.writer.write_logit",
    /// `attention_connection.writer.discount.retention_logit`: retention gates of the mixer.
    MixerRetentionLogit => "attention_connection.writer.discount.retention_logit",
    /// `ffn_norm.weight`: RMS norm gain in front of the feed-forward part.
    FfnNorm => "ffn_norm.weight",
    /// `ffn_connection.reader.read_logit`: read gates of the feed-forward part.
    FfnReadLogit => "ffn_connection.reader.read_logit",
    /// `ffn_connection.writer.write_logit`: write gates of the feed-forward part.
    FfnWriteLogit => "ffn_connection.writer.write_logit",
    /// `ffn_connection.writer.discount.retention_logit`: retention gates of the feed-forward part.
    FfnRetentionLogit => "ffn_connection.writer.discount.retention_logit",
    /// `shortcut_moe_pre_norm.weight`: RMS norm gain in front of router and routed experts.
    MoeShortcutNorm => "shortcut_moe_pre_norm.weight",
    /// `shortcut_moe_reader.read_logit`: read gates of the shortcut path (trunk only).
    MoeShortcutReadLogit => "shortcut_moe_reader.read_logit",
    /// `attention.wq.weight`: query projection (GDP mixer and sparse attention).
    MixerWq => "attention.wq.weight",
    /// `attention.wk.weight`: key projection (GDP mixer and sparse attention).
    MixerWk => "attention.wk.weight",
    /// `attention.wv.weight`: value projection (GDP mixer and sparse attention).
    MixerWv => "attention.wv.weight",
    /// `attention.wo.weight`: output projection (GDP mixer and sparse attention).
    MixerWo => "attention.wo.weight",
    /// `attention.wo_gate.weight`: output gate projection of the GDP mixer.
    GdpOutputGate => "attention.wo_gate.weight",
    /// `attention.w_decay.weight`: decay projection of the GDP mixer.
    GdpDecayProj => "attention.w_decay.weight",
    /// `attention.w_beta.weight`: beta projection of the GDP mixer.
    GdpBetaProj => "attention.w_beta.weight",
    /// `attention.q_conv1d.weight`: causal convolution on the queries of the GDP mixer.
    GdpConvQ => "attention.q_conv1d.weight",
    /// `attention.k_conv1d.weight`: causal convolution on the keys of the GDP mixer.
    GdpConvK => "attention.k_conv1d.weight",
    /// `attention.v_conv1d.weight`: causal convolution on the values of the GDP mixer.
    GdpConvV => "attention.v_conv1d.weight",
    /// `attention.decay.A_log`: decay parameter of the GDP mixer.
    GdpDecayALog => "attention.decay.A_log",
    /// `attention.decay.dt_bias`: decay bias of the GDP mixer.
    GdpDecayDtBias => "attention.decay.dt_bias",
    /// `attention.o_norm.weight`: output norm gain of the GDP mixer.
    GdpOutputNorm => "attention.o_norm.weight",
    /// `attention.indexer.wq_b.weight`: query projection of the indexer.
    IndexerWqB => "attention.indexer.wq_b.weight",
    /// `attention.indexer.wk.weight`: key projection of the indexer.
    IndexerWk => "attention.indexer.wk.weight",
    /// `attention.indexer.weights_proj.weight`: head weight projection of the indexer.
    IndexerWeightsProj => "attention.indexer.weights_proj.weight",
    /// `attention.indexer.q_input_norm.weight`: layer norm gain on the indexer input.
    IndexerQNormWeight => "attention.indexer.q_input_norm.weight",
    /// `attention.indexer.q_input_norm.bias`: layer norm bias on the indexer input.
    IndexerQNormBias => "attention.indexer.q_input_norm.bias",
    /// `attention.indexer.k_norm.weight`: layer norm gain on the indexer keys.
    IndexerKNormWeight => "attention.indexer.k_norm.weight",
    /// `attention.indexer.k_norm.bias`: layer norm bias on the indexer keys.
    IndexerKNormBias => "attention.indexer.k_norm.bias",
    /// `ffn.ffn.w1.weight`: first matrix of a dense feed-forward.
    DenseFfnW1 => "ffn.ffn.w1.weight",
    /// `ffn.ffn.w2.weight`: second matrix of a dense feed-forward.
    DenseFfnW2 => "ffn.ffn.w2.weight",
    /// `gate.weight`: router matrix, one row per expert.
    RouterGate => "gate.weight",
    /// `router_biases`: per-expert selection bias (`F32`).
    RouterBias => "router_biases",
    /// `routed_expert_down_proj.weight`: projection from the residual width to the latent width.
    ExpertDownProj => "routed_expert_down_proj.weight",
    /// `routed_expert_norm.weight`: RMS norm gain on the summed expert output.
    ExpertNorm => "routed_expert_norm.weight",
    /// `routed_expert_up_proj.weight`: projection from the latent width back to the residual.
    ExpertUpProj => "routed_expert_up_proj.weight",
    /// `shared_experts.w1.weight`: first matrix of the shared expert.
    SharedExpertW1 => "shared_experts.w1.weight",
    /// `shared_experts.w2.weight`: second matrix of the shared expert.
    SharedExpertW2 => "shared_experts.w2.weight",
}

/// The two matrices of a routed expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ExpertProj {
    /// `w1`: latent width to expert inner width, logical shape `[expert_hidden, latent]`.
    W1,
    /// `w2`: expert inner width back to latent width, logical shape `[latent, expert_hidden]`.
    W2,
}

impl ExpertProj {
    fn suffix(self) -> &'static str {
        match self {
            ExpertProj::W1 => "w1.weight",
            ExpertProj::W2 => "w2.weight",
        }
    }
}

/// A tensor of one layer of the image encoder (`vision_encoder.transformer.layers.<i>.…`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum VisionLayerPart {
    /// `attention_norm.weight`
    AttentionNorm,
    /// `attention.wq.weight`
    Wq,
    /// `attention.wk.weight`
    Wk,
    /// `attention.wv.weight`
    Wv,
    /// `attention.wo.weight`
    Wo,
    /// `ffn_norm.weight`
    FfnNorm,
    /// `feed_forward.w1.weight`
    FeedForwardW1,
    /// `feed_forward.w2.weight`
    FeedForwardW2,
    /// `feed_forward.w3.weight`
    FeedForwardW3,
}

impl VisionLayerPart {
    /// Every part, in declaration order.
    pub const ALL: [VisionLayerPart; 9] = [
        VisionLayerPart::AttentionNorm,
        VisionLayerPart::Wq,
        VisionLayerPart::Wk,
        VisionLayerPart::Wv,
        VisionLayerPart::Wo,
        VisionLayerPart::FfnNorm,
        VisionLayerPart::FeedForwardW1,
        VisionLayerPart::FeedForwardW2,
        VisionLayerPart::FeedForwardW3,
    ];

    /// The tensor name suffix after `vision_encoder.transformer.layers.<i>.`.
    pub fn suffix(self) -> &'static str {
        match self {
            VisionLayerPart::AttentionNorm => "attention_norm.weight",
            VisionLayerPart::Wq => "attention.wq.weight",
            VisionLayerPart::Wk => "attention.wk.weight",
            VisionLayerPart::Wv => "attention.wv.weight",
            VisionLayerPart::Wo => "attention.wo.weight",
            VisionLayerPart::FfnNorm => "ffn_norm.weight",
            VisionLayerPart::FeedForwardW1 => "feed_forward.w1.weight",
            VisionLayerPart::FeedForwardW2 => "feed_forward.w2.weight",
            VisionLayerPart::FeedForwardW3 => "feed_forward.w3.weight",
        }
    }

    fn from_suffix(suffix: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|part| part.suffix() == suffix)
    }
}

/// A tensor of the image branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum VisionPart {
    /// `vision_encoder.patch_conv.weight`
    PatchConv,
    /// `vision_encoder.ln_pre.weight`
    LnPre,
    /// `vision_encoder.transformer.layers.<index>.…`
    Layer {
        /// Encoder layer index.
        index: usize,
        /// Tensor within the layer.
        part: VisionLayerPart,
    },
    /// `pre_mm_projector_norm.weight`
    PreProjectorNorm,
    /// `patch_merger.merging_layer.weight`
    PatchMerger,
    /// `vision_language_adapter.w_in.weight`
    AdapterIn,
    /// `vision_language_adapter.w_out.weight`
    AdapterOut,
}

/// A weight tensor of the checkpoint, identified by its role.
///
/// [`TensorKey::name`] and [`TensorKey::parse`] convert between keys and tensor names and are
/// exact inverses of each other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TensorKey {
    /// `tok_embeddings.weight`: token embedding table `[vocab, dim]`.
    TokenEmbedding,
    /// `output.weight`: output head `[vocab, dim]`.
    OutputHead,
    /// `norm.weight`: final RMS norm gain.
    FinalNorm,
    /// `wide_residual_readout.read_logit`: read gates in front of the final norm.
    ReadoutLogit,
    /// A tensor of a sublayer: `layers.<index>.<part>` or `mtp_layers.<index>.<part>`.
    Layer {
        /// Trunk or MTP head.
        stack: Stack,
        /// Sublayer index as used in the name.
        index: usize,
        /// Tensor within the sublayer.
        part: LayerPart,
    },
    /// A routed expert matrix: `layers.<layer>.experts.<expert>.w1.weight` (or `w2`).
    Expert {
        /// Trunk or MTP head.
        stack: Stack,
        /// Sublayer index as used in the name.
        layer: usize,
        /// Expert index.
        expert: usize,
        /// Which of the two matrices.
        proj: ExpertProj,
    },
    /// `mtp_linear.weight`: input projection of the MTP head.
    MtpLinear,
    /// `mtp_norm.weight`
    MtpNorm,
    /// `mtp_norm_e.weight`: norm on the embedding input of the MTP head.
    MtpNormE,
    /// `mtp_norm_h.weight`: norm on the hidden input of the MTP head.
    MtpNormH,
    /// A tensor of the image branch.
    Vision(VisionPart),
}

/// What a stored tensor is in relation to its [`TensorKey`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TensorKind {
    /// The weight itself.
    Weight,
    /// The E8M0 block scales of an MXFP4 weight (`….weight_scale`).
    Mxfp4Scale,
    /// The `F32` block scales of an FP8 grid (`….qscale_weight`).
    Fp8Scale,
}

fn parse_index(text: &str) -> Option<usize> {
    let canonical = text == "0" || (!text.starts_with('0') && !text.is_empty());
    if canonical && text.bytes().all(|b| b.is_ascii_digit()) {
        text.parse().ok()
    } else {
        None
    }
}

impl TensorKey {
    /// A trunk sublayer tensor.
    pub fn layer(index: usize, part: LayerPart) -> Self {
        TensorKey::Layer {
            stack: Stack::Main,
            index,
            part,
        }
    }

    /// A tensor of an MTP block.
    pub fn mtp_layer(index: usize, part: LayerPart) -> Self {
        TensorKey::Layer {
            stack: Stack::Mtp,
            index,
            part,
        }
    }

    /// A routed expert matrix of the trunk.
    pub fn expert(layer: usize, expert: usize, proj: ExpertProj) -> Self {
        TensorKey::Expert {
            stack: Stack::Main,
            layer,
            expert,
            proj,
        }
    }

    /// The tensor name of the weight in the checkpoint.
    pub fn name(&self) -> String {
        match *self {
            TensorKey::TokenEmbedding => "tok_embeddings.weight".to_string(),
            TensorKey::OutputHead => "output.weight".to_string(),
            TensorKey::FinalNorm => "norm.weight".to_string(),
            TensorKey::ReadoutLogit => "wide_residual_readout.read_logit".to_string(),
            TensorKey::Layer { stack, index, part } => {
                format!("{}.{index}.{}", stack.prefix(), part.suffix())
            }
            TensorKey::Expert {
                stack,
                layer,
                expert,
                proj,
            } => format!(
                "{}.{layer}.experts.{expert}.{}",
                stack.prefix(),
                proj.suffix()
            ),
            TensorKey::MtpLinear => "mtp_linear.weight".to_string(),
            TensorKey::MtpNorm => "mtp_norm.weight".to_string(),
            TensorKey::MtpNormE => "mtp_norm_e.weight".to_string(),
            TensorKey::MtpNormH => "mtp_norm_h.weight".to_string(),
            TensorKey::Vision(part) => match part {
                VisionPart::PatchConv => "vision_encoder.patch_conv.weight".to_string(),
                VisionPart::LnPre => "vision_encoder.ln_pre.weight".to_string(),
                VisionPart::Layer { index, part } => format!(
                    "vision_encoder.transformer.layers.{index}.{}",
                    part.suffix()
                ),
                VisionPart::PreProjectorNorm => "pre_mm_projector_norm.weight".to_string(),
                VisionPart::PatchMerger => "patch_merger.merging_layer.weight".to_string(),
                VisionPart::AdapterIn => "vision_language_adapter.w_in.weight".to_string(),
                VisionPart::AdapterOut => "vision_language_adapter.w_out.weight".to_string(),
            },
        }
    }

    /// Parses the name of a weight tensor. Returns `None` for names outside the scheme and for
    /// scale tensors (use [`classify`] for those).
    pub fn parse(name: &str) -> Option<Self> {
        let fixed = match name {
            "tok_embeddings.weight" => Some(TensorKey::TokenEmbedding),
            "output.weight" => Some(TensorKey::OutputHead),
            "norm.weight" => Some(TensorKey::FinalNorm),
            "wide_residual_readout.read_logit" => Some(TensorKey::ReadoutLogit),
            "mtp_linear.weight" => Some(TensorKey::MtpLinear),
            "mtp_norm.weight" => Some(TensorKey::MtpNorm),
            "mtp_norm_e.weight" => Some(TensorKey::MtpNormE),
            "mtp_norm_h.weight" => Some(TensorKey::MtpNormH),
            "vision_encoder.patch_conv.weight" => Some(TensorKey::Vision(VisionPart::PatchConv)),
            "vision_encoder.ln_pre.weight" => Some(TensorKey::Vision(VisionPart::LnPre)),
            "pre_mm_projector_norm.weight" => Some(TensorKey::Vision(VisionPart::PreProjectorNorm)),
            "patch_merger.merging_layer.weight" => Some(TensorKey::Vision(VisionPart::PatchMerger)),
            "vision_language_adapter.w_in.weight" => Some(TensorKey::Vision(VisionPart::AdapterIn)),
            "vision_language_adapter.w_out.weight" => {
                Some(TensorKey::Vision(VisionPart::AdapterOut))
            }
            _ => None,
        };
        if fixed.is_some() {
            return fixed;
        }
        if let Some(rest) = name.strip_prefix("vision_encoder.transformer.layers.") {
            let (index, suffix) = rest.split_once('.')?;
            return Some(TensorKey::Vision(VisionPart::Layer {
                index: parse_index(index)?,
                part: VisionLayerPart::from_suffix(suffix)?,
            }));
        }
        for stack in [Stack::Main, Stack::Mtp] {
            let Some(rest) = name
                .strip_prefix(stack.prefix())
                .and_then(|rest| rest.strip_prefix('.'))
            else {
                continue;
            };
            let (index, suffix) = rest.split_once('.')?;
            let index = parse_index(index)?;
            if let Some(rest) = suffix.strip_prefix("experts.") {
                let (expert, proj) = rest.split_once('.')?;
                let proj = match proj {
                    "w1.weight" => ExpertProj::W1,
                    "w2.weight" => ExpertProj::W2,
                    _ => return None,
                };
                return Some(TensorKey::Expert {
                    stack,
                    layer: index,
                    expert: parse_index(expert)?,
                    proj,
                });
            }
            return Some(TensorKey::Layer {
                stack,
                index,
                part: LayerPart::from_suffix(suffix)?,
            });
        }
        None
    }
}

impl fmt::Display for TensorKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// Classifies any stored tensor name: the key of the weight it belongs to and whether it is the
/// weight itself or one of its scale tensors. `None` for names outside the scheme.
pub fn classify(name: &str) -> Option<(TensorKey, TensorKind)> {
    match weight_of_scale(name) {
        Some((weight, kind)) => {
            let kind = match kind {
                ScaleKind::E8m0 => TensorKind::Mxfp4Scale,
                ScaleKind::F32 => TensorKind::Fp8Scale,
            };
            Some((TensorKey::parse(&weight)?, kind))
        }
        None => Some((TensorKey::parse(name)?, TensorKind::Weight)),
    }
}

/// Accounting group of a tensor. Used for parameter counts and for the bytes read per token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Group {
    /// Token embedding table. One row is read per token.
    Embedding,
    /// Output head. Read completely for every token.
    OutputHead,
    /// GDP mixers: projections, convolutions, decay parameters, output norm.
    GdpMixer,
    /// Sparse attention including its indexer.
    SparseAttention,
    /// Dense feed-forward sublayers.
    DenseFfn,
    /// Router, latent projections and the norms of the shortcut and latent paths.
    MoeRouter,
    /// Shared (always active) experts.
    SharedExperts,
    /// Routed experts of the trunk. Only the top-k per sublayer are read per token.
    RoutedExperts,
    /// Norm gains and residual read/write/retention gates of the trunk, final norm and readout.
    NormsResidual,
    /// Everything of the MTP head except its routed experts.
    MtpDense,
    /// Routed experts of the MTP head.
    MtpExperts,
    /// Image encoder, projector and adapter.
    Vision,
    /// Tensors outside the naming scheme.
    Unknown,
}

impl Group {
    /// Every group, in reporting order.
    pub const ALL: [Group; 13] = [
        Group::Embedding,
        Group::OutputHead,
        Group::GdpMixer,
        Group::SparseAttention,
        Group::DenseFfn,
        Group::MoeRouter,
        Group::SharedExperts,
        Group::RoutedExperts,
        Group::NormsResidual,
        Group::MtpDense,
        Group::MtpExperts,
        Group::Vision,
        Group::Unknown,
    ];

    /// Human readable label.
    pub fn label(self) -> &'static str {
        match self {
            Group::Embedding => "embedding",
            Group::OutputHead => "output head",
            Group::GdpMixer => "GDP mixers",
            Group::SparseAttention => "sparse attention + indexer",
            Group::DenseFfn => "dense FFN",
            Group::MoeRouter => "MoE router + latent projections",
            Group::SharedExperts => "MoE shared experts",
            Group::RoutedExperts => "MoE routed experts",
            Group::NormsResidual => "norms + residual gates",
            Group::MtpDense => "MTP dense",
            Group::MtpExperts => "MTP routed experts",
            Group::Vision => "vision",
            Group::Unknown => "unknown",
        }
    }

    /// `true` for the dense trunk groups that are read completely for every token.
    pub fn is_dense_trunk(self) -> bool {
        matches!(
            self,
            Group::GdpMixer
                | Group::SparseAttention
                | Group::DenseFfn
                | Group::MoeRouter
                | Group::SharedExperts
                | Group::NormsResidual
        )
    }

    /// `true` for the groups that make up the text model without MTP head and image branch.
    pub fn is_text_model(self) -> bool {
        self.is_dense_trunk()
            || matches!(
                self,
                Group::Embedding | Group::OutputHead | Group::RoutedExperts
            )
    }

    /// The group of a tensor. The plan decides whether the shared projection names
    /// (`attention.wq` and so on) belong to a GDP mixer or to a sparse attention.
    pub fn of(key: &TensorKey, plan: &LayerPlan) -> Group {
        match *key {
            TensorKey::TokenEmbedding => Group::Embedding,
            TensorKey::OutputHead => Group::OutputHead,
            TensorKey::FinalNorm | TensorKey::ReadoutLogit => Group::NormsResidual,
            TensorKey::Layer {
                stack: Stack::Mtp, ..
            }
            | TensorKey::MtpLinear
            | TensorKey::MtpNorm
            | TensorKey::MtpNormE
            | TensorKey::MtpNormH => Group::MtpDense,
            TensorKey::Expert {
                stack: Stack::Mtp, ..
            } => Group::MtpExperts,
            TensorKey::Expert {
                stack: Stack::Main, ..
            } => Group::RoutedExperts,
            TensorKey::Vision(_) => Group::Vision,
            TensorKey::Layer {
                stack: Stack::Main,
                index,
                part,
            } => {
                use LayerPart::*;
                match part {
                    MixerNorm | MixerReadLogit | MixerWriteLogit | MixerRetentionLogit
                    | FfnNorm | FfnReadLogit | FfnWriteLogit | FfnRetentionLogit => {
                        Group::NormsResidual
                    }
                    MoeShortcutNorm | MoeShortcutReadLogit | RouterGate | RouterBias
                    | ExpertDownProj | ExpertNorm | ExpertUpProj => Group::MoeRouter,
                    SharedExpertW1 | SharedExpertW2 => Group::SharedExperts,
                    DenseFfnW1 | DenseFfnW2 => Group::DenseFfn,
                    GdpOutputGate | GdpDecayProj | GdpBetaProj | GdpConvQ | GdpConvK | GdpConvV
                    | GdpDecayALog | GdpDecayDtBias | GdpOutputNorm => Group::GdpMixer,
                    IndexerWqB | IndexerWk | IndexerWeightsProj | IndexerQNormWeight
                    | IndexerQNormBias | IndexerKNormWeight | IndexerKNormBias => {
                        Group::SparseAttention
                    }
                    MixerWq | MixerWk | MixerWv | MixerWo => match plan.mixer_kind(index) {
                        Some(MixerKind::Gdp) => Group::GdpMixer,
                        Some(MixerKind::SparseAttention) => Group::SparseAttention,
                        None => Group::Unknown,
                    },
                }
            }
        }
    }
}

const GDP_PARTS: [LayerPart; 13] = [
    LayerPart::MixerWq,
    LayerPart::MixerWk,
    LayerPart::MixerWv,
    LayerPart::MixerWo,
    LayerPart::GdpOutputGate,
    LayerPart::GdpDecayProj,
    LayerPart::GdpBetaProj,
    LayerPart::GdpConvQ,
    LayerPart::GdpConvK,
    LayerPart::GdpConvV,
    LayerPart::GdpDecayALog,
    LayerPart::GdpDecayDtBias,
    LayerPart::GdpOutputNorm,
];

const SPARSE_ATTENTION_PARTS: [LayerPart; 11] = [
    LayerPart::MixerWq,
    LayerPart::MixerWk,
    LayerPart::MixerWv,
    LayerPart::MixerWo,
    LayerPart::IndexerWqB,
    LayerPart::IndexerWk,
    LayerPart::IndexerWeightsProj,
    LayerPart::IndexerQNormWeight,
    LayerPart::IndexerQNormBias,
    LayerPart::IndexerKNormWeight,
    LayerPart::IndexerKNormBias,
];

const MIXER_CONNECTION_PARTS: [LayerPart; 3] = [
    LayerPart::MixerReadLogit,
    LayerPart::MixerWriteLogit,
    LayerPart::MixerRetentionLogit,
];

const FFN_CONNECTION_PARTS: [LayerPart; 3] = [
    LayerPart::FfnReadLogit,
    LayerPart::FfnWriteLogit,
    LayerPart::FfnRetentionLogit,
];

const MOE_DENSE_PARTS: [LayerPart; 8] = [
    LayerPart::MoeShortcutNorm,
    LayerPart::RouterGate,
    LayerPart::RouterBias,
    LayerPart::ExpertDownProj,
    LayerPart::ExpertNorm,
    LayerPart::ExpertUpProj,
    LayerPart::SharedExpertW1,
    LayerPart::SharedExpertW2,
];

/// Lists every weight tensor a checkpoint with the given `params.json` is expected to contain.
///
/// The list follows from the block structure: which sublayers are GDP mixers, sparse attention,
/// dense feed-forward or mixtures of experts, how many experts there are, and whether an MTP head
/// and an image encoder exist. Scale tensors are not listed; whether a weight has one is a
/// property of the stored file.
pub fn expected_keys(params: &ModelParams) -> Vec<TensorKey> {
    let plan = params.layer_plan();
    let mut keys = vec![
        TensorKey::TokenEmbedding,
        TensorKey::OutputHead,
        TensorKey::FinalNorm,
        TensorKey::ReadoutLogit,
    ];
    let push_moe = |keys: &mut Vec<TensorKey>, stack: Stack, layer: usize| {
        for part in MOE_DENSE_PARTS {
            keys.push(TensorKey::Layer {
                stack,
                index: layer,
                part,
            });
        }
        for expert in 0..params.moe.num_experts {
            for proj in [ExpertProj::W1, ExpertProj::W2] {
                keys.push(TensorKey::Expert {
                    stack,
                    layer,
                    expert,
                    proj,
                });
            }
        }
    };
    for block in plan.blocks() {
        let i = block.mixer_index;
        keys.push(TensorKey::layer(i, LayerPart::MixerNorm));
        keys.extend(MIXER_CONNECTION_PARTS.map(|part| TensorKey::layer(i, part)));
        match block.mixer {
            MixerKind::Gdp => keys.extend(GDP_PARTS.map(|part| TensorKey::layer(i, part))),
            MixerKind::SparseAttention => {
                keys.extend(SPARSE_ATTENTION_PARTS.map(|part| TensorKey::layer(i, part)))
            }
        }
        match block.ffn {
            FfnKind::None => {}
            FfnKind::Dense { index } => {
                keys.push(TensorKey::layer(index, LayerPart::FfnNorm));
                keys.extend(FFN_CONNECTION_PARTS.map(|part| TensorKey::layer(index, part)));
                keys.push(TensorKey::layer(index, LayerPart::DenseFfnW1));
                keys.push(TensorKey::layer(index, LayerPart::DenseFfnW2));
            }
            FfnKind::Moe => {
                keys.push(TensorKey::layer(i, LayerPart::FfnNorm));
                keys.extend(FFN_CONNECTION_PARTS.map(|part| TensorKey::layer(i, part)));
                keys.push(TensorKey::layer(i, LayerPart::MoeShortcutReadLogit));
                push_moe(&mut keys, Stack::Main, i);
            }
        }
    }
    if let Some(mtp) = &params.mtp {
        for i in 0..mtp.n_layers {
            keys.push(TensorKey::mtp_layer(i, LayerPart::MixerNorm));
            keys.push(TensorKey::mtp_layer(i, LayerPart::FfnNorm));
            keys.extend(SPARSE_ATTENTION_PARTS.map(|part| TensorKey::mtp_layer(i, part)));
            if mtp.is_moe {
                push_moe(&mut keys, Stack::Mtp, i);
            }
        }
        keys.extend([
            TensorKey::MtpLinear,
            TensorKey::MtpNorm,
            TensorKey::MtpNormE,
            TensorKey::MtpNormH,
        ]);
    }
    if let Some(vision) = &params.vision_encoder {
        keys.push(TensorKey::Vision(VisionPart::PatchConv));
        keys.push(TensorKey::Vision(VisionPart::LnPre));
        for index in 0..vision.num_hidden_layers {
            keys.extend(
                VisionLayerPart::ALL
                    .map(|part| TensorKey::Vision(VisionPart::Layer { index, part })),
            );
        }
        if vision.add_pre_mm_projector_layer_norm {
            keys.push(TensorKey::Vision(VisionPart::PreProjectorNorm));
        }
        keys.push(TensorKey::Vision(VisionPart::PatchMerger));
        keys.push(TensorKey::Vision(VisionPart::AdapterIn));
        keys.push(TensorKey::Vision(VisionPart::AdapterOut));
    }
    keys
}

/// The logical shape a weight must have according to `params.json`.
///
/// "Logical" means the shape of the weight matrix itself; an MXFP4 tensor is stored with half
/// that many columns. Returns `None` if the key does not apply to the architecture (a mixer
/// tensor on a sublayer that is not a mixer, an MTP or image tensor without the respective
/// section).
///
/// The widths follow from the sections of `params.json`:
///
/// - GDP mixer: `q = n_qk_heads * qk_head_dim`, `k = q * num_householder`,
///   `v = n_v_heads * v_head_dim * num_householder`, output width `n_v_heads * v_head_dim`;
/// - sparse attention: queries `n_heads * head_dim`, keys and values `n_kv_heads * head_dim`;
/// - indexer: `dsa.n_heads * dsa.head_dim` queries, `dsa.head_dim` keys;
/// - experts: `expert_hidden_dim x expert_latent_dim`.
pub fn expected_shape(key: &TensorKey, params: &ModelParams) -> Option<Vec<usize>> {
    let d = params.dim;
    let streams = params.residual.wide_residual.num_residuals;
    let moe = &params.moe;
    Some(match *key {
        TensorKey::TokenEmbedding | TensorKey::OutputHead => vec![params.vocab_size, d],
        TensorKey::FinalNorm => vec![d],
        TensorKey::ReadoutLogit => vec![streams],
        TensorKey::MtpLinear => {
            params.mtp.as_ref()?;
            vec![d, 2 * d]
        }
        TensorKey::MtpNorm | TensorKey::MtpNormE | TensorKey::MtpNormH => {
            params.mtp.as_ref()?;
            vec![d]
        }
        TensorKey::Expert { stack, proj, .. } => {
            if stack == Stack::Mtp {
                params.mtp.as_ref()?;
            }
            match proj {
                ExpertProj::W1 => vec![moe.expert_hidden_dim, moe.expert_latent_dim],
                ExpertProj::W2 => vec![moe.expert_latent_dim, moe.expert_hidden_dim],
            }
        }
        TensorKey::Layer { stack, index, part } => {
            let (mixer, dsa) = match stack {
                Stack::Main => (params.layer_plan().mixer_kind(index), &params.dsa),
                Stack::Mtp => (Some(MixerKind::SparseAttention), &params.mtp.as_ref()?.dsa),
            };
            let gdp = &params.gdp;
            let gdp_q = gdp.n_qk_heads * gdp.qk_head_dim;
            let gdp_k = gdp_q * gdp.num_householder;
            let gdp_v = gdp.n_v_heads * gdp.v_head_dim * gdp.num_householder;
            let gdp_out = gdp.n_v_heads * gdp.v_head_dim;
            let attention_q = params.n_heads * params.head_dim;
            let attention_kv = params.n_kv_heads * params.head_dim;
            use LayerPart::*;
            match part {
                MixerNorm | FfnNorm | MoeShortcutNorm | IndexerQNormWeight | IndexerQNormBias => {
                    vec![d]
                }
                MixerReadLogit | MixerWriteLogit | MixerRetentionLogit | FfnReadLogit
                | FfnWriteLogit | FfnRetentionLogit | MoeShortcutReadLogit => vec![streams],
                MixerWq => match mixer? {
                    MixerKind::Gdp => vec![gdp_q, d],
                    MixerKind::SparseAttention => vec![attention_q, d],
                },
                MixerWk => match mixer? {
                    MixerKind::Gdp => vec![gdp_k, d],
                    MixerKind::SparseAttention => vec![attention_kv, d],
                },
                MixerWv => match mixer? {
                    MixerKind::Gdp => vec![gdp_v, d],
                    MixerKind::SparseAttention => vec![attention_kv, d],
                },
                MixerWo => match mixer? {
                    MixerKind::Gdp => vec![d, gdp_out],
                    MixerKind::SparseAttention => vec![d, attention_q],
                },
                GdpOutputGate => vec![gdp_out, d],
                GdpDecayProj => vec![gdp.n_v_heads, d],
                GdpBetaProj => vec![gdp.n_v_heads * gdp.num_householder, d],
                GdpConvQ => vec![gdp_q, gdp.conv_kernel_size],
                GdpConvK => vec![gdp_k, gdp.conv_kernel_size],
                GdpConvV => vec![gdp_v, gdp.conv_kernel_size],
                GdpDecayALog | GdpDecayDtBias => vec![gdp.n_v_heads],
                GdpOutputNorm => vec![gdp_out],
                IndexerWqB => vec![dsa.n_heads * dsa.head_dim, d],
                IndexerWk => vec![dsa.head_dim, d],
                IndexerWeightsProj => vec![dsa.n_heads, d],
                IndexerKNormWeight | IndexerKNormBias => vec![dsa.head_dim],
                DenseFfnW1 => vec![params.hidden_dim, d],
                DenseFfnW2 => vec![d, params.hidden_dim],
                RouterGate => vec![moe.num_experts, d],
                RouterBias => vec![moe.num_experts],
                ExpertDownProj => vec![moe.expert_latent_dim, d],
                ExpertNorm => vec![moe.expert_latent_dim],
                ExpertUpProj => vec![d, moe.expert_latent_dim],
                SharedExpertW1 => vec![moe.expert_hidden_dim, d],
                SharedExpertW2 => vec![d, moe.expert_hidden_dim],
            }
        }
        TensorKey::Vision(part) => {
            let vision = params.vision_encoder.as_ref()?;
            let width = vision.hidden_size;
            let inner = vision.intermediate_size;
            match part {
                VisionPart::PatchConv => vec![
                    width,
                    vision.num_channels,
                    vision.patch_size,
                    vision.patch_size,
                ],
                VisionPart::LnPre | VisionPart::PreProjectorNorm => vec![width],
                VisionPart::PatchMerger => vec![
                    width,
                    width * vision.spatial_merge_size * vision.spatial_merge_size,
                ],
                VisionPart::AdapterIn => vec![d, width],
                VisionPart::AdapterOut => vec![d, d],
                VisionPart::Layer { part, .. } => match part {
                    VisionLayerPart::AttentionNorm | VisionLayerPart::FfnNorm => vec![width],
                    VisionLayerPart::Wq
                    | VisionLayerPart::Wk
                    | VisionLayerPart::Wv
                    | VisionLayerPart::Wo => vec![width, width],
                    VisionLayerPart::FeedForwardW1 | VisionLayerPart::FeedForwardW3 => {
                        vec![inner, width]
                    }
                    VisionLayerPart::FeedForwardW2 => vec![width, inner],
                },
            }
        }
    })
}

/// A deviation of the stored tensors from what `params.json` implies.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LayoutIssue {
    /// A tensor the architecture needs is not in the checkpoint.
    Missing {
        /// Expected tensor name.
        name: String,
    },
    /// A stored tensor that the naming scheme or the architecture does not account for.
    Unexpected {
        /// Stored tensor name.
        name: String,
    },
    /// A scale tensor without its weight.
    OrphanScale {
        /// Stored tensor name.
        name: String,
    },
    /// Weight and scale tensor do not fit together.
    BadWeight {
        /// Weight tensor name.
        name: String,
        /// Reason.
        message: String,
    },
    /// The block size of an FP8 grid differs from `quantization.block_size_in`.
    BlockSize {
        /// Weight tensor name.
        name: String,
        /// Block size found in the tensor shapes.
        found: usize,
        /// Block size declared in `params.json`.
        expected: usize,
    },
    /// The logical shape of a weight differs from what `params.json` implies.
    Shape {
        /// Weight tensor name.
        name: String,
        /// Logical shape found.
        found: Vec<usize>,
        /// Shape required by `params.json`.
        expected: Vec<usize>,
    },
    /// A routed expert is not stored in the format `moe.experts_fake_quant` declares.
    ExpertFormat {
        /// Weight tensor name.
        name: String,
        /// Label of the format found.
        found: String,
    },
}

impl fmt::Display for LayoutIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LayoutIssue::Missing { name } => write!(f, "missing tensor {name}"),
            LayoutIssue::Unexpected { name } => write!(f, "unexpected tensor {name}"),
            LayoutIssue::OrphanScale { name } => write!(f, "scale tensor {name} has no weight"),
            LayoutIssue::BadWeight { name, message } => write!(f, "{name}: {message}"),
            LayoutIssue::BlockSize {
                name,
                found,
                expected,
            } => write!(
                f,
                "{name}: scale block size {found}, params.json says {expected}"
            ),
            LayoutIssue::Shape {
                name,
                found,
                expected,
            } => write!(
                f,
                "{name}: shape {found:?}, params.json implies {expected:?}"
            ),
            LayoutIssue::ExpertFormat { name, found } => {
                write!(f, "{name}: routed expert stored as {found}")
            }
        }
    }
}

/// The routed experts of one sublayer.
#[derive(Clone, Debug)]
pub struct ExpertStack<'a> {
    /// `w1` of every expert, indexed by expert number. Logical shape `[expert_hidden, latent]`.
    pub w1: Vec<WeightView<'a>>,
    /// `w2` of every expert, indexed by expert number. Logical shape `[latent, expert_hidden]`.
    pub w2: Vec<WeightView<'a>>,
}

impl ExpertStack<'_> {
    /// Number of experts.
    pub fn len(&self) -> usize {
        self.w1.len()
    }

    /// `true` if there is no expert.
    pub fn is_empty(&self) -> bool {
        self.w1.is_empty()
    }
}

/// An opened checkpoint directory in Mistral format.
#[derive(Debug)]
pub struct MistralCheckpoint {
    dir: PathBuf,
    params: ModelParams,
    plan: LayerPlan,
    catalog: Catalog,
}

impl MistralCheckpoint {
    /// Opens a checkpoint directory: reads `params.json`, maps all weight files and validates
    /// their headers.
    ///
    /// Tensor data is not read. Whether the tensors match the architecture is a separate
    /// question, answered by [`MistralCheckpoint::check_layout`].
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref();
        let params = ModelParams::load(dir.join(PARAMS_FILE))?;
        let catalog = Catalog::open_dir(dir)?;
        Ok(Self::from_parts(dir, params, catalog))
    }

    /// Combines already loaded parts.
    pub fn from_parts(dir: impl AsRef<Path>, params: ModelParams, catalog: Catalog) -> Self {
        let plan = params.layer_plan();
        MistralCheckpoint {
            dir: dir.as_ref().to_path_buf(),
            params,
            plan,
            catalog,
        }
    }

    /// The directory the checkpoint was opened from.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The parsed `params.json`.
    pub fn params(&self) -> &ModelParams {
        &self.params
    }

    /// The block structure of the trunk.
    pub fn plan(&self) -> &LayerPlan {
        &self.plan
    }

    /// All stored tensors.
    pub fn catalog(&self) -> &Catalog {
        &self.catalog
    }

    /// `true` if the weight for the key is stored.
    pub fn contains(&self, key: &TensorKey) -> bool {
        self.catalog.contains(&key.name())
    }

    /// The weight for a key, with its scales attached.
    pub fn weight(&self, key: &TensorKey) -> Result<WeightView<'_>> {
        WeightView::new(&self.catalog, &key.name())
    }

    /// The weight with the given tensor name, with its scales attached.
    pub fn weight_by_name(&self, name: &str) -> Result<WeightView<'_>> {
        WeightView::new(&self.catalog, name)
    }

    /// A tensor of a trunk sublayer.
    pub fn layer(&self, index: usize, part: LayerPart) -> Result<WeightView<'_>> {
        self.weight(&TensorKey::layer(index, part))
    }

    /// One matrix of one routed expert.
    pub fn expert(
        &self,
        stack: Stack,
        layer: usize,
        expert: usize,
        proj: ExpertProj,
    ) -> Result<WeightView<'_>> {
        self.weight(&TensorKey::Expert {
            stack,
            layer,
            expert,
            proj,
        })
    }

    /// All `moe.num_experts` routed experts of a sublayer.
    ///
    /// In the file the experts of a sublayer are separate tensors (`w1`, its scales, `w2`, its
    /// scales, expert after expert, in lexicographic name order) and a sublayer may be split
    /// across two shard files, so there is no single contiguous block to hand out.
    pub fn expert_stack(&self, stack: Stack, layer: usize) -> Result<ExpertStack<'_>> {
        let count = self.params.moe.num_experts;
        let mut w1 = Vec::with_capacity(count);
        let mut w2 = Vec::with_capacity(count);
        for expert in 0..count {
            w1.push(self.expert(stack, layer, expert, ExpertProj::W1)?);
            w2.push(self.expert(stack, layer, expert, ExpertProj::W2)?);
        }
        Ok(ExpertStack { w1, w2 })
    }

    /// Compares the stored tensors with what `params.json` implies.
    ///
    /// An empty result means: every expected weight exists and has the shape `params.json`
    /// implies, there is no tensor the scheme does not explain, every scale tensor fits its
    /// weight, FP8 grids use the declared block size and routed experts are stored as declared.
    pub fn check_layout(&self) -> Vec<LayoutIssue> {
        let mut issues = Vec::new();
        let expected = expected_keys(&self.params);
        let mut expected_names = HashSet::with_capacity(expected.len());
        let experts_are_mxfp4 = self.params.moe.experts_fake_quant == "mxfp4";
        for key in &expected {
            let name = key.name();
            if !self.catalog.contains(&name) {
                issues.push(LayoutIssue::Missing { name: name.clone() });
            } else {
                match WeightView::new(&self.catalog, &name) {
                    Err(error) => issues.push(LayoutIssue::BadWeight {
                        name: name.clone(),
                        message: error.to_string(),
                    }),
                    Ok(view) => {
                        if let WeightFormat::Bf16Fp8Grid { block } = view.format()
                            && block != self.params.quantization.block_size_in
                        {
                            issues.push(LayoutIssue::BlockSize {
                                name: name.clone(),
                                found: block,
                                expected: self.params.quantization.block_size_in,
                            });
                        }
                        if let Some(expected) = expected_shape(key, &self.params)
                            && view.shape() != expected
                        {
                            issues.push(LayoutIssue::Shape {
                                name: name.clone(),
                                found: view.shape().to_vec(),
                                expected,
                            });
                        }
                        if matches!(key, TensorKey::Expert { .. })
                            && experts_are_mxfp4
                            && view.format() != WeightFormat::Mxfp4
                        {
                            issues.push(LayoutIssue::ExpertFormat {
                                name: name.clone(),
                                found: view.format().label(),
                            });
                        }
                    }
                }
            }
            expected_names.insert(name);
        }
        for tensor in self.catalog.iter() {
            let name = tensor.name();
            match weight_of_scale(name) {
                Some((weight, _)) => {
                    if !self.catalog.contains(&weight) {
                        issues.push(LayoutIssue::OrphanScale {
                            name: name.to_string(),
                        });
                    } else if !expected_names.contains(&weight) {
                        issues.push(LayoutIssue::Unexpected {
                            name: name.to_string(),
                        });
                    }
                }
                None => {
                    if !expected_names.contains(name) {
                        issues.push(LayoutIssue::Unexpected {
                            name: name.to_string(),
                        });
                    }
                }
            }
        }
        issues
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_part_suffixes_are_unique_and_round_trip() {
        let mut seen = HashSet::new();
        for &part in LayerPart::ALL {
            assert!(seen.insert(part.suffix()), "{part:?}");
            assert_eq!(LayerPart::from_suffix(part.suffix()), Some(part));
        }
        assert_eq!(LayerPart::ALL.len(), 39);
        for part in VisionLayerPart::ALL {
            assert_eq!(VisionLayerPart::from_suffix(part.suffix()), Some(part));
        }
    }

    #[test]
    fn names_from_the_published_checkpoint() {
        let cases = [
            ("tok_embeddings.weight", TensorKey::TokenEmbedding),
            ("output.weight", TensorKey::OutputHead),
            ("norm.weight", TensorKey::FinalNorm),
            ("wide_residual_readout.read_logit", TensorKey::ReadoutLogit),
            (
                "layers.0.attention.wq.weight",
                TensorKey::layer(0, LayerPart::MixerWq),
            ),
            (
                "layers.12.attention.indexer.wq_b.weight",
                TensorKey::layer(12, LayerPart::IndexerWqB),
            ),
            (
                "layers.71.ffn.ffn.w2.weight",
                TensorKey::layer(71, LayerPart::DenseFfnW2),
            ),
            (
                "layers.5.attention_connection.writer.discount.retention_logit",
                TensorKey::layer(5, LayerPart::MixerRetentionLogit),
            ),
            (
                "layers.66.router_biases",
                TensorKey::layer(66, LayerPart::RouterBias),
            ),
            (
                "layers.32.attention.decay.A_log",
                TensorKey::layer(32, LayerPart::GdpDecayALog),
            ),
            (
                "layers.12.experts.511.w2.weight",
                TensorKey::expert(12, 511, ExpertProj::W2),
            ),
            (
                "mtp_layers.0.experts.10.w1.weight",
                TensorKey::Expert {
                    stack: Stack::Mtp,
                    layer: 0,
                    expert: 10,
                    proj: ExpertProj::W1,
                },
            ),
            (
                "mtp_layers.0.shared_experts.w1.weight",
                TensorKey::mtp_layer(0, LayerPart::SharedExpertW1),
            ),
            ("mtp_linear.weight", TensorKey::MtpLinear),
            ("mtp_norm_e.weight", TensorKey::MtpNormE),
            (
                "vision_encoder.transformer.layers.29.feed_forward.w3.weight",
                TensorKey::Vision(VisionPart::Layer {
                    index: 29,
                    part: VisionLayerPart::FeedForwardW3,
                }),
            ),
            (
                "patch_merger.merging_layer.weight",
                TensorKey::Vision(VisionPart::PatchMerger),
            ),
        ];
        for (name, key) in cases {
            assert_eq!(TensorKey::parse(name), Some(key), "{name}");
            assert_eq!(key.name(), name);
            assert_eq!(key.to_string(), name);
            assert_eq!(classify(name), Some((key, TensorKind::Weight)));
        }
    }

    #[test]
    fn scale_tensors_classify_to_their_weight() {
        assert_eq!(
            classify("layers.12.experts.3.w1.weight_scale"),
            Some((
                TensorKey::expert(12, 3, ExpertProj::W1),
                TensorKind::Mxfp4Scale
            ))
        );
        assert_eq!(
            classify("layers.1.ffn.ffn.w1.qscale_weight"),
            Some((
                TensorKey::layer(1, LayerPart::DenseFfnW1),
                TensorKind::Fp8Scale
            ))
        );
        assert_eq!(
            classify("mtp_linear.qscale_weight"),
            Some((TensorKey::MtpLinear, TensorKind::Fp8Scale))
        );
        assert_eq!(TensorKey::parse("mtp_linear.qscale_weight"), None);
    }

    #[test]
    fn rejects_names_outside_the_scheme() {
        for name in [
            "",
            "layers",
            "layers.",
            "layers.0",
            "layers.0.",
            "layers.x.attention.wq.weight",
            "layers.00.attention.wq.weight",
            "layers.01.attention.wq.weight",
            "layers.-1.attention.wq.weight",
            "layers.+1.attention.wq.weight",
            "layers.1.attention.wq",
            "layers.1.attention.wq.weight.extra",
            "layers.1.experts.2.w3.weight",
            "layers.1.experts.x.w1.weight",
            "layers.1.experts.02.w1.weight",
            "layers.99999999999999999999999.attention.wq.weight",
            "xlayers.1.attention.wq.weight",
            "mtp_layers1.attention.wq.weight",
            "vision_encoder.transformer.layers.0.feed_forward.w4.weight",
            "tok_embeddings.weight ",
            "Output.weight",
        ] {
            assert_eq!(TensorKey::parse(name), None, "{name:?}");
            assert_eq!(classify(name), None, "{name:?}");
        }
    }

    #[test]
    fn groups() {
        let plan = LayerPlan::parse("M-M*EMEM-").unwrap();
        let group = |key: TensorKey| Group::of(&key, &plan);
        assert_eq!(group(TensorKey::TokenEmbedding), Group::Embedding);
        assert_eq!(group(TensorKey::OutputHead), Group::OutputHead);
        assert_eq!(group(TensorKey::FinalNorm), Group::NormsResidual);
        assert_eq!(
            group(TensorKey::layer(0, LayerPart::MixerWq)),
            Group::GdpMixer
        );
        assert_eq!(
            group(TensorKey::layer(3, LayerPart::MixerWq)),
            Group::SparseAttention
        );
        // Sublayer 1 is a dense FFN, there is no mixer.
        assert_eq!(
            group(TensorKey::layer(1, LayerPart::MixerWq)),
            Group::Unknown
        );
        assert_eq!(
            group(TensorKey::layer(1, LayerPart::DenseFfnW1)),
            Group::DenseFfn
        );
        assert_eq!(
            group(TensorKey::layer(3, LayerPart::IndexerWk)),
            Group::SparseAttention
        );
        assert_eq!(
            group(TensorKey::layer(3, LayerPart::RouterGate)),
            Group::MoeRouter
        );
        assert_eq!(
            group(TensorKey::layer(3, LayerPart::MoeShortcutNorm)),
            Group::MoeRouter
        );
        assert_eq!(
            group(TensorKey::layer(3, LayerPart::SharedExpertW2)),
            Group::SharedExperts
        );
        assert_eq!(
            group(TensorKey::layer(3, LayerPart::FfnNorm)),
            Group::NormsResidual
        );
        assert_eq!(
            group(TensorKey::expert(3, 0, ExpertProj::W1)),
            Group::RoutedExperts
        );
        assert_eq!(
            group(TensorKey::mtp_layer(0, LayerPart::MixerWq)),
            Group::MtpDense
        );
        assert_eq!(group(TensorKey::MtpLinear), Group::MtpDense);
        assert_eq!(
            group(TensorKey::Expert {
                stack: Stack::Mtp,
                layer: 0,
                expert: 1,
                proj: ExpertProj::W2
            }),
            Group::MtpExperts
        );
        assert_eq!(
            group(TensorKey::Vision(VisionPart::PatchConv)),
            Group::Vision
        );
        assert!(Group::GdpMixer.is_dense_trunk() && Group::GdpMixer.is_text_model());
        assert!(!Group::OutputHead.is_dense_trunk() && Group::OutputHead.is_text_model());
        assert!(!Group::MtpDense.is_text_model() && !Group::Vision.is_text_model());
    }
}
