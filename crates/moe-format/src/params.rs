//! Typed view of `params.json`, the architecture description of the Mistral checkpoint format.
//!
//! The structure mirrors the file of Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) field by
//! field. The rules are:
//!
//! - A field that carries a value in the published file is **required**. If it is missing, or has
//!   the wrong type, loading fails with an error that names the field.
//! - A field that is `null` in the published file is kept as an optional raw JSON value, because
//!   its type is not known.
//! - The sections `vision_encoder`, `mtp` and `converted` are optional as a whole.
//! - Fields this crate does not know are **kept**: every section collects them in its `extra`
//!   map, and serialising a [`ModelParams`] writes them out again.
//!
//! String settings (`"squared_relu"`, `"NORMALIZED_SIGMOID"`, ...) stay strings on purpose. This
//! crate describes the file; deciding which settings an engine supports is up to the model code.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{Error, Result};

/// Fields of a section that this crate has no typed slot for.
pub type Extra = BTreeMap<String, Value>;

/// Largest width, head count or kernel size [`ModelParams::validate`] accepts. A product of three
/// of them fits into 64 bits.
const MAX_SIZE: usize = 1 << 20;

/// Most experts of a sublayer, and most layers of the image encoder and of the MTP head.
const MAX_COUNT: usize = 1 << 14;

/// The complete `params.json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelParams {
    /// Width of the residual stream (hidden size).
    pub dim: usize,
    /// Number of sublayers, equal to the length of [`ModelParams::hybrid_layer_pattern`].
    pub n_layers: usize,
    /// Head width of the sparse attention.
    pub head_dim: usize,
    /// Inner width of the dense feed-forward sublayers.
    pub hidden_dim: usize,
    /// Number of query heads of the sparse attention.
    pub n_heads: usize,
    /// Number of key/value heads of the sparse attention.
    pub n_kv_heads: usize,
    /// RoPE base. Present in the file although the text model uses no positional encoding.
    pub rope_theta: f64,
    /// Epsilon of the RMS norms.
    pub norm_eps: f64,
    /// Vocabulary size.
    pub vocab_size: usize,
    /// Whether the output head shares the embedding matrix.
    pub tied_embeddings: bool,
    /// Maximum context length in tokens.
    pub max_position_embeddings: usize,
    /// `null` in the published file.
    pub ragged_attention: Option<Value>,
    /// Positional encoding mode of the attention (`"nope"`: none).
    pub nope: String,
    /// `null` in the published file.
    pub softmax_tanh_gating: Option<Value>,
    /// `null` in the published file.
    pub llama_4_scaling: Option<Value>,
    /// `null` in the published file.
    pub q_lora_rank: Option<Value>,
    /// `null` in the published file.
    pub qk_rope_head_dim: Option<Value>,
    /// `null` in the published file.
    pub qk_nope_head_dim: Option<Value>,
    /// `null` in the published file.
    pub kv_lora_rank: Option<Value>,
    /// `null` in the published file.
    pub v_head_dim: Option<Value>,
    /// Scalable-softmax switch of the attention.
    pub ssmax_scaling: bool,
    /// Learned RoPE switch.
    pub lerope: bool,
    /// Sparse attention with indexer ("DSA").
    pub dsa: DsaParams,
    /// `null` in the published file.
    pub yarn: Option<Value>,
    /// `null` in the published file.
    pub kv_sharing: Option<Value>,
    /// Mixture of experts.
    pub moe: MoeParams,
    /// Image encoder. Absent for text-only checkpoints.
    pub vision_encoder: Option<VisionEncoderParams>,
    /// Multi-token prediction head. Absent if the checkpoint has none.
    pub mtp: Option<MtpParams>,
    /// One character per sublayer: `M` GDP mixer, `*` sparse attention, `-` dense feed-forward,
    /// `E` mixture of experts. See [`LayerPlan`].
    pub hybrid_layer_pattern: String,
    /// Naming scheme of the tensors (`"megatron"`).
    pub layer_naming_convention: String,
    /// Activation of the feed-forward sublayers (`"squared_relu"`).
    pub ffn_type: String,
    /// Scale of the tanh clamp in front of the squared ReLU.
    pub squared_relu_tanh_clamp_scale: f64,
    /// Whether the logits are computed in 32-bit floats.
    pub unemb_logits_in_fp32: bool,
    /// Recurrent GDP mixer.
    pub gdp: GdpParams,
    /// Residual stream layout.
    pub residual: ResidualParams,
    /// Quantisation of the dense weights and activations.
    pub quantization: QuantizationParams,
    /// Conversions already applied to the checkpoint.
    pub converted: Option<ConvertedParams>,
    /// Unknown top-level fields.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `dsa` (also nested in `mtp`): sparse attention with a learned indexer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DsaParams {
    /// Number of context positions the indexer selects.
    pub topk: usize,
    /// Number of indexer heads.
    pub n_heads: usize,
    /// Width of one indexer head.
    pub head_dim: usize,
    /// RoPE width inside the indexer (0: none).
    pub rope_head_dim: usize,
    /// Whether the indexer follows the positional mode of the attention.
    pub match_nope: bool,
    /// Scalable-softmax switch.
    pub ssmax_scaling: bool,
    /// Epsilon of the indexer layer norms.
    pub norm_eps: f64,
    /// Comma separated list with one entry per sublayer (`"off"` or `"full"`); `null` inside
    /// `mtp`.
    pub sharing: Option<String>,
    /// Whether the indexer runs on FP8 values.
    pub fp8_indexer: bool,
    /// Whether the key/value cache is kept in FP8.
    pub fp8_kv_cache: bool,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

impl DsaParams {
    /// The entries of [`DsaParams::sharing`], one per sublayer, or `None` if the field is null.
    pub fn sharing_per_sublayer(&self) -> Option<Vec<&str>> {
        self.sharing
            .as_deref()
            .map(|s| s.split(',').map(str::trim).collect())
    }
}

/// Section `moe`: router and experts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MoeParams {
    /// Training-time parallelism setting.
    pub expert_parallel: usize,
    /// Training-time parallelism setting.
    pub expert_model_parallel: usize,
    /// Routing period.
    pub route_every_n: usize,
    /// Number of leading layers that use a dense feed-forward instead.
    pub first_k_dense_replace: usize,
    /// Number of routed experts per MoE sublayer.
    pub num_experts: usize,
    /// Number of experts selected per token (top-k).
    pub num_experts_per_tok: usize,
    /// Number of expert groups.
    pub num_expert_groups: usize,
    /// Number of groups selected per token.
    pub num_expert_groups_per_tok: usize,
    /// Scale applied to the normalised routing weights.
    pub routed_scale: f64,
    /// Inner width of one expert.
    pub expert_hidden_dim: usize,
    /// Number of shared (always active) experts.
    pub num_shared_experts: usize,
    /// Width of the latent space the routed experts work in.
    pub expert_latent_dim: usize,
    /// Whether the summed expert output is RMS-normalised in latent space.
    pub expert_latent_rms_norm: bool,
    /// Whether the router reads the residual before the mixer of its block ("shortcut MoE").
    pub shortcut_moe_pos1: bool,
    /// Number format of the routed experts (`"mxfp4"`).
    pub experts_fake_quant: String,
    /// How routing scores become weights (`"NORMALIZED_SIGMOID"`).
    pub renorm_strategy: String,
    /// Whether a per-expert bias enters the selection.
    pub use_load_balancing_bias: bool,
    /// Where that bias is applied (`"score"`).
    pub router_bias_space: String,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `vision_encoder`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VisionEncoderParams {
    /// Token id that stands for one image patch.
    pub image_token_id: u32,
    /// Token id that ends a row of patches.
    pub image_break_token_id: u32,
    /// Token id that ends an image.
    pub image_end_token_id: u32,
    /// Inner width of the encoder feed-forward.
    pub intermediate_size: usize,
    /// Number of encoder layers.
    pub num_hidden_layers: usize,
    /// Number of attention heads.
    pub num_attention_heads: usize,
    /// Projector type (`"patch_merge"`).
    pub mm_projector_id: String,
    /// Side length of the patch squares merged into one token.
    pub spatial_merge_size: usize,
    /// Width of the encoder.
    pub hidden_size: usize,
    /// Number of colour channels.
    pub num_channels: usize,
    /// Nominal image side length in pixels.
    pub image_size: usize,
    /// Largest accepted image side length in pixels.
    pub max_image_size: usize,
    /// Patch side length in pixels.
    pub patch_size: usize,
    /// RoPE base of the encoder.
    pub rope_theta: f64,
    /// Whether a layer norm precedes the projector.
    pub add_pre_mm_projector_layer_norm: bool,
    /// Whether the adapter has biases.
    pub adapter_bias: bool,
    /// Whether the projector uses the tanh approximation of GELU.
    pub projector_gelu_tanh_approximate: bool,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `mtp`: the multi-token prediction (draft) head.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MtpParams {
    /// Number of extra blocks (`mtp_layers.N`).
    pub n_layers: usize,
    /// Number of future tokens the head can draft.
    pub depth: usize,
    /// `null` in the published file.
    pub ragged_attention: Option<Value>,
    /// Which trunk activations feed the head (`"-1"`: the last).
    pub target_activation_layers: String,
    /// Norm naming scheme (`"megatron"`).
    pub norm_strategy: String,
    /// `null` in the published file.
    pub dspark: Option<Value>,
    /// Whether the block has a mixture of experts.
    pub is_moe: bool,
    /// Positional encoding mode (`"nope"`).
    pub nope: String,
    /// Whether the block uses the shortcut MoE wiring.
    pub shortcut_moe: bool,
    /// Sparse attention settings of the block.
    pub dsa: DsaParams,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `gdp`: the recurrent "gated delta product" mixer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdpParams {
    /// Number of query/key heads.
    pub n_qk_heads: usize,
    /// Number of value heads.
    pub n_v_heads: usize,
    /// Width of one query/key head.
    pub qk_head_dim: usize,
    /// Width of one value head.
    pub v_head_dim: usize,
    /// Kernel size of the causal convolutions on q, k and v.
    pub conv_kernel_size: usize,
    /// Output gate type (`"mamba2"`).
    pub output_gate: String,
    /// Decay parameterisation.
    pub decay: GdpDecayParams,
    /// Number of Householder factors per step.
    pub num_householder: usize,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `gdp.decay`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GdpDecayParams {
    /// Activation that maps the decay parameter to a rate (`"softplus"`).
    pub activation: String,
    /// `null` in the published file.
    pub lower_bound: Option<Value>,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `residual`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ResidualParams {
    /// `null` in the published file.
    pub residual_discount: Option<Value>,
    /// Parallel residual streams.
    pub wide_residual: WideResidualParams,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `residual.wide_residual`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WideResidualParams {
    /// Number of parallel residual streams.
    pub num_residuals: usize,
    /// Whether the embedding has one row per stream.
    pub wide_embedding: bool,
    /// Training-time initialisation of the write gates.
    pub write_init_scale: f64,
    /// Retention (forgetting) of the streams.
    pub retention: RetentionParams,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `residual.wide_residual.retention`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RetentionParams {
    /// Training-time initialisation.
    pub init: f64,
    /// Largest fraction of a stream that one write can forget.
    pub max_forget: f64,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `quantization`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct QuantizationParams {
    /// Scale granularity of activations (`"BLOCK"`).
    pub qscheme_act: String,
    /// Element format of quantised weights (`"fp8_e4m3"`).
    pub qformat_weight: String,
    /// Whether activation scales are computed at run time.
    pub qdynamic_act: bool,
    /// Scale granularity of weights (`"BLOCK"`).
    pub qscheme_weight: String,
    /// Whether scales are powers of two (E8M0).
    pub use_ue8m0_for_qscales: bool,
    /// Block extent along the output axis (rows).
    pub block_size_out: usize,
    /// Block extent along the input axis (columns).
    pub block_size_in: usize,
    /// Whether the key/value activations are quantised.
    pub quantize_kv_a: bool,
    /// Element format of quantised activations (`"fp8_e4m3"`).
    pub qformat_act: String,
    /// Whether the attention projections are quantised.
    pub quantize_attn_projections: bool,
    /// Whether the query projection of the indexer is quantised.
    pub quantize_indexer_q_projection: bool,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

/// Section `converted`: conversions already applied to the stored tensors.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConvertedParams {
    /// Routed experts are stored as packed MXFP4 (`U8` data plus `U8` block scales).
    #[serde(rename = "PackMxfp4RoutedExperts")]
    pub pack_mxfp4_routed_experts: bool,
    /// Unknown fields of this section.
    #[serde(flatten)]
    pub extra: Extra,
}

impl ModelParams {
    /// Parses and validates `params.json` from a string.
    pub fn from_json(json: &str) -> Result<Self> {
        Self::parse(json.as_bytes(), Path::new(""))
    }

    /// Reads, parses and validates a `params.json` file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes = std::fs::read(path).map_err(|source| Error::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::parse(&bytes, path)
    }

    fn parse(bytes: &[u8], path: &Path) -> Result<Self> {
        let error = |message: String| Error::Params {
            path: PathBuf::from(path),
            message,
        };
        let params: ModelParams =
            serde_json::from_slice(bytes).map_err(|e| error(e.to_string()))?;
        params.validate().map_err(error)?;
        Ok(params)
    }

    /// Checks the internal consistency of the file.
    ///
    /// Called by [`ModelParams::from_json`] and [`ModelParams::load`]. The checks are structural
    /// (lengths, counts, non-zero sizes); they do not judge whether an engine supports the
    /// settings.
    pub fn validate(&self) -> std::result::Result<(), String> {
        let plan = LayerPlan::parse(&self.hybrid_layer_pattern)?;
        if plan.num_sublayers() != self.n_layers {
            return Err(format!(
                "hybrid_layer_pattern has {} symbols but n_layers is {}",
                plan.num_sublayers(),
                self.n_layers
            ));
        }
        for (name, value) in [
            ("dim", self.dim),
            ("vocab_size", self.vocab_size),
            (
                "quantization.block_size_in",
                self.quantization.block_size_in,
            ),
            (
                "quantization.block_size_out",
                self.quantization.block_size_out,
            ),
            (
                "residual.wide_residual.num_residuals",
                self.residual.wide_residual.num_residuals,
            ),
        ] {
            if value == 0 {
                return Err(format!("{name} must not be zero"));
            }
        }
        self.check_sizes()?;
        if let Some(sharing) = self.dsa.sharing_per_sublayer()
            && sharing.len() != self.n_layers
        {
            return Err(format!(
                "dsa.sharing has {} entries but n_layers is {}",
                sharing.len(),
                self.n_layers
            ));
        }
        if plan.moe_layers().next().is_some() || self.mtp.as_ref().is_some_and(|m| m.is_moe) {
            if self.moe.num_experts == 0 {
                return Err("moe.num_experts must not be zero".to_string());
            }
            if self.moe.num_experts_per_tok > self.moe.num_experts {
                return Err(format!(
                    "moe.num_experts_per_tok ({}) exceeds moe.num_experts ({})",
                    self.moe.num_experts_per_tok, self.moe.num_experts
                ));
            }
        }
        Ok(())
    }

    /// Refuses sizes no model has. Some are lengths of lists that are built before a tensor is
    /// looked up, others are multiplied with each other.
    fn check_sizes(&self) -> std::result::Result<(), String> {
        let check = |section: &str, limit: usize, sizes: &[(&str, usize)]| match sizes
            .iter()
            .find(|(_, value)| *value > limit)
        {
            Some((name, value)) => Err(format!("{section}{name} is {value}, the limit is {limit}")),
            None => Ok(()),
        };
        let dsa = |section: &str, dsa: &DsaParams| {
            check(
                section,
                MAX_SIZE,
                &[("n_heads", dsa.n_heads), ("head_dim", dsa.head_dim)],
            )
        };
        // Token ids have 32 bits.
        check("", u32::MAX as usize, &[("vocab_size", self.vocab_size)])?;
        check(
            "",
            MAX_SIZE,
            &[
                ("dim", self.dim),
                ("hidden_dim", self.hidden_dim),
                ("head_dim", self.head_dim),
                ("n_heads", self.n_heads),
                ("n_kv_heads", self.n_kv_heads),
            ],
        )?;
        dsa("dsa.", &self.dsa)?;
        check(
            "moe.",
            MAX_SIZE,
            &[
                ("expert_hidden_dim", self.moe.expert_hidden_dim),
                ("expert_latent_dim", self.moe.expert_latent_dim),
            ],
        )?;
        check("moe.", MAX_COUNT, &[("num_experts", self.moe.num_experts)])?;
        check(
            "gdp.",
            MAX_SIZE,
            &[
                ("n_qk_heads", self.gdp.n_qk_heads),
                ("n_v_heads", self.gdp.n_v_heads),
                ("qk_head_dim", self.gdp.qk_head_dim),
                ("v_head_dim", self.gdp.v_head_dim),
                ("num_householder", self.gdp.num_householder),
                ("conv_kernel_size", self.gdp.conv_kernel_size),
            ],
        )?;
        let streams = self.residual.wide_residual.num_residuals;
        check(
            "residual.wide_residual.",
            MAX_SIZE,
            &[("num_residuals", streams)],
        )?;
        if let Some(mtp) = &self.mtp {
            check("mtp.", MAX_COUNT, &[("n_layers", mtp.n_layers)])?;
            dsa("mtp.dsa.", &mtp.dsa)?;
        }
        if let Some(vision) = &self.vision_encoder {
            check(
                "vision_encoder.",
                MAX_COUNT,
                &[("num_hidden_layers", vision.num_hidden_layers)],
            )?;
            check(
                "vision_encoder.",
                MAX_SIZE,
                &[
                    ("hidden_size", vision.hidden_size),
                    ("intermediate_size", vision.intermediate_size),
                    ("num_channels", vision.num_channels),
                    ("patch_size", vision.patch_size),
                    ("spatial_merge_size", vision.spatial_merge_size),
                ],
            )?;
        }
        Ok(())
    }

    /// The block structure encoded in [`ModelParams::hybrid_layer_pattern`].
    ///
    /// Cannot fail for values that passed [`ModelParams::validate`]; for hand-built values with a
    /// broken pattern the plan is empty.
    pub fn layer_plan(&self) -> LayerPlan {
        LayerPlan::parse(&self.hybrid_layer_pattern).unwrap_or_default()
    }
}

/// Kind of the sequence mixer of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MixerKind {
    /// Recurrent GDP mixer, pattern symbol `M`.
    Gdp,
    /// Sparse attention with indexer, pattern symbol `*`.
    SparseAttention,
}

/// Kind of the feed-forward part of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FfnKind {
    /// The block has no feed-forward part.
    None,
    /// Dense feed-forward, pattern symbol `-`. Its tensors are named after its own sublayer
    /// index.
    Dense {
        /// Sublayer index of the feed-forward, used in its tensor names.
        index: usize,
    },
    /// Mixture of experts, pattern symbol `E`. Its tensors are named after the sublayer index of
    /// the block's mixer.
    Moe,
}

/// One block: a mixer plus at most one feed-forward part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Block {
    /// Sublayer index of the mixer. Tensor names `layers.<index>.…` of the mixer and of a MoE
    /// part use this number.
    pub mixer_index: usize,
    /// Kind of the mixer.
    pub mixer: MixerKind,
    /// Feed-forward part.
    pub ffn: FfnKind,
}

/// The block structure of the trunk, derived from `hybrid_layer_pattern`.
///
/// The pattern has one symbol per sublayer. A mixer symbol (`M` or `*`) opens a block; a directly
/// following `-` or `E` is the feed-forward part of that block. The tensor names carry sublayer
/// indices (positions in the pattern), not block indices:
///
/// - the mixer of a block and a MoE part use the position of the mixer symbol,
/// - a dense feed-forward uses the position of its own `-` symbol.
///
/// Example: in `M-M*EM` the tensors are `layers.0` (GDP), `layers.1` (dense FFN), `layers.2` (GDP
/// without FFN), `layers.3` (sparse attention and its MoE) and `layers.5` (GDP).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LayerPlan {
    blocks: Vec<Block>,
    num_sublayers: usize,
}

impl LayerPlan {
    /// Parses a pattern. Fails on unknown symbols and on a feed-forward symbol that does not
    /// directly follow a mixer.
    pub fn parse(pattern: &str) -> std::result::Result<Self, String> {
        let mut blocks: Vec<Block> = Vec::new();
        let mut open = false; // the last block can still take a feed-forward part
        let mut num_sublayers = 0;
        for (index, symbol) in pattern.chars().enumerate() {
            num_sublayers += 1;
            let mixer = match symbol {
                'M' => Some(MixerKind::Gdp),
                '*' => Some(MixerKind::SparseAttention),
                '-' | 'E' => None,
                other => {
                    return Err(format!(
                        "hybrid_layer_pattern: unknown symbol {other:?} at position {index}"
                    ));
                }
            };
            match (mixer, blocks.last_mut()) {
                (Some(mixer), _) => {
                    blocks.push(Block {
                        mixer_index: index,
                        mixer,
                        ffn: FfnKind::None,
                    });
                    open = true;
                }
                (None, Some(block)) if open => {
                    block.ffn = if symbol == '-' {
                        FfnKind::Dense { index }
                    } else {
                        FfnKind::Moe
                    };
                    open = false;
                }
                _ => {
                    return Err(format!(
                        "hybrid_layer_pattern: {symbol:?} at position {index} does not follow a \
                         mixer"
                    ));
                }
            }
        }
        Ok(LayerPlan {
            blocks,
            num_sublayers,
        })
    }

    /// All blocks in order.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Number of sublayers (symbols of the pattern).
    pub fn num_sublayers(&self) -> usize {
        self.num_sublayers
    }

    /// The block whose mixer sits at the given sublayer index.
    pub fn block_at_mixer(&self, sublayer: usize) -> Option<&Block> {
        self.blocks
            .binary_search_by_key(&sublayer, |b| b.mixer_index)
            .ok()
            .map(|i| &self.blocks[i])
    }

    /// Kind of the mixer at a sublayer index, or `None` if that sublayer is not a mixer.
    pub fn mixer_kind(&self, sublayer: usize) -> Option<MixerKind> {
        self.block_at_mixer(sublayer).map(|b| b.mixer)
    }

    /// Sublayer indices (as used in tensor names) of all blocks with a mixture of experts.
    pub fn moe_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.blocks
            .iter()
            .filter(|b| b.ffn == FfnKind::Moe)
            .map(|b| b.mixer_index)
    }

    /// Sublayer indices (as used in tensor names) of all dense feed-forward parts.
    pub fn dense_ffn_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.blocks.iter().filter_map(|b| match b.ffn {
            FfnKind::Dense { index } => Some(index),
            _ => None,
        })
    }

    /// Sublayer indices of all mixers of the given kind.
    pub fn mixer_layers(&self, kind: MixerKind) -> impl Iterator<Item = usize> + '_ {
        self.blocks
            .iter()
            .filter(move |b| b.mixer == kind)
            .map(|b| b.mixer_index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `params.json` of the public tiny checkpoint of the same architecture
    /// (`tiny-random/nemochonk-nano-95b-a7b-preview`), which has the same fields as the real one.
    const TINY_PARAMS: &str = include_str!("../tests/data/tiny-params.json");

    /// `params.json` of `mistralai/NemoChonk-Nano-95B-A7B-Preview`.
    const NANO_PARAMS: &str = include_str!("../tests/data/nano-params.json");

    #[test]
    fn parses_the_real_file() {
        let p = ModelParams::from_json(NANO_PARAMS).unwrap();
        assert_eq!(p.dim, 3072);
        assert_eq!(p.n_layers, 72);
        assert_eq!(p.hidden_dim, 12288);
        assert_eq!(p.vocab_size, 262144);
        assert_eq!(p.max_position_embeddings, 1_048_576);
        assert_eq!((p.n_heads, p.n_kv_heads, p.head_dim), (16, 1, 256));
        assert_eq!(p.norm_eps, 1e-5);
        assert_eq!(p.nope, "nope");
        assert!(!p.tied_embeddings && p.unemb_logits_in_fp32);
        assert_eq!(p.dsa.topk, 2048);
        assert_eq!(p.dsa.norm_eps, 1e-6);
        assert_eq!((p.moe.num_experts, p.moe.num_experts_per_tok), (512, 10));
        assert_eq!(
            (p.moe.expert_hidden_dim, p.moe.expert_latent_dim),
            (4096, 768)
        );
        assert_eq!(p.moe.routed_scale, 3.16);
        assert_eq!(p.moe.experts_fake_quant, "mxfp4");
        assert_eq!(p.moe.renorm_strategy, "NORMALIZED_SIGMOID");
        assert_eq!(p.gdp.n_qk_heads, 24);
        assert_eq!(p.gdp.num_householder, 3);
        assert_eq!(p.gdp.decay.activation, "softplus");
        assert_eq!(p.residual.wide_residual.num_residuals, 3);
        assert_eq!(p.residual.wide_residual.retention.max_forget, 0.1);
        assert_eq!(p.quantization.qformat_weight, "fp8_e4m3");
        assert_eq!(
            (p.quantization.block_size_out, p.quantization.block_size_in),
            (1, 32)
        );
        assert!(p.quantization.use_ue8m0_for_qscales);
        assert_eq!(p.squared_relu_tanh_clamp_scale, 16.0);
        let vision = p.vision_encoder.as_ref().unwrap();
        assert_eq!(
            (
                vision.hidden_size,
                vision.num_hidden_layers,
                vision.patch_size
            ),
            (2048, 30, 14)
        );
        let mtp = p.mtp.as_ref().unwrap();
        assert_eq!((mtp.n_layers, mtp.depth), (1, 3));
        assert_eq!(mtp.dsa.sharing, None);
        assert!(!mtp.dsa.fp8_kv_cache && p.dsa.fp8_kv_cache);
        assert!(p.converted.as_ref().unwrap().pack_mxfp4_routed_experts);
        assert!(p.ragged_attention.is_none() && p.yarn.is_none());
        assert!(p.extra.is_empty() && p.moe.extra.is_empty() && mtp.extra.is_empty());
    }

    #[test]
    fn real_layer_plan() {
        let p = ModelParams::from_json(NANO_PARAMS).unwrap();
        let plan = p.layer_plan();
        assert_eq!(plan.num_sublayers(), 72);
        assert_eq!(plan.blocks().len(), 40);
        assert_eq!(plan.mixer_layers(MixerKind::Gdp).count(), 32);
        assert_eq!(
            plan.mixer_layers(MixerKind::SparseAttention)
                .collect::<Vec<_>>(),
            [5, 12, 21, 30, 39, 48, 57, 64]
        );
        assert_eq!(plan.dense_ffn_layers().collect::<Vec<_>>(), [1, 3, 69, 71]);
        assert_eq!(
            plan.moe_layers().collect::<Vec<_>>(),
            [
                5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50,
                52, 54, 57, 59, 61, 64, 66
            ]
        );
        // Blocks without a feed-forward part.
        let bare = plan
            .blocks()
            .iter()
            .filter(|b| b.ffn == FfnKind::None)
            .count();
        assert_eq!(bare, 8);
        // `dsa.sharing` marks exactly the sparse attention sublayers with "full".
        let sharing = p.dsa.sharing_per_sublayer().unwrap();
        let full: Vec<usize> = (0..72).filter(|&i| sharing[i] == "full").collect();
        assert_eq!(full, [5, 12, 21, 30, 39, 48, 57, 64]);
        assert_eq!(plan.mixer_kind(5), Some(MixerKind::SparseAttention));
        assert_eq!(plan.mixer_kind(4), Some(MixerKind::Gdp));
        assert_eq!(plan.mixer_kind(6), None);
    }

    #[test]
    fn parses_the_tiny_file() {
        let p = ModelParams::from_json(TINY_PARAMS).unwrap();
        assert_eq!((p.dim, p.n_layers, p.moe.num_experts), (32, 9, 16));
        assert_eq!(p.hybrid_layer_pattern, "M-M*EMEM-");
        let plan = p.layer_plan();
        assert_eq!(
            plan.blocks(),
            [
                Block {
                    mixer_index: 0,
                    mixer: MixerKind::Gdp,
                    ffn: FfnKind::Dense { index: 1 }
                },
                Block {
                    mixer_index: 2,
                    mixer: MixerKind::Gdp,
                    ffn: FfnKind::None
                },
                Block {
                    mixer_index: 3,
                    mixer: MixerKind::SparseAttention,
                    ffn: FfnKind::Moe
                },
                Block {
                    mixer_index: 5,
                    mixer: MixerKind::Gdp,
                    ffn: FfnKind::Moe
                },
                Block {
                    mixer_index: 7,
                    mixer: MixerKind::Gdp,
                    ffn: FfnKind::Dense { index: 8 }
                },
            ]
        );
    }

    #[test]
    fn serialising_keeps_every_field() {
        for text in [NANO_PARAMS, TINY_PARAMS] {
            let original: Value = serde_json::from_str(text).unwrap();
            let params = ModelParams::from_json(text).unwrap();
            let written = serde_json::to_value(&params).unwrap();
            assert_eq!(written, original);
            let again: ModelParams = serde_json::from_value(written).unwrap();
            assert_eq!(again, params);
        }
    }

    #[test]
    fn unknown_fields_are_kept() {
        let mut value: Value = serde_json::from_str(TINY_PARAMS).unwrap();
        value["new_top"] = serde_json::json!({"a": [1, 2, 3]});
        value["moe"]["new_moe"] = serde_json::json!(7);
        value["mtp"]["dsa"]["new_nested"] = serde_json::json!("x");
        value["gdp"]["decay"]["new_decay"] = serde_json::json!(null);
        value["residual"]["wide_residual"]["retention"]["new_r"] = serde_json::json!(0.5);
        value["quantization"]["new_q"] = serde_json::json!(true);
        value["converted"]["OtherConversion"] = serde_json::json!(false);
        value["vision_encoder"]["new_v"] = serde_json::json!([]);
        let params = ModelParams::from_json(&value.to_string()).unwrap();
        assert_eq!(params.extra["new_top"], serde_json::json!({"a": [1, 2, 3]}));
        assert_eq!(params.moe.extra["new_moe"], serde_json::json!(7));
        assert_eq!(
            params.mtp.as_ref().unwrap().dsa.extra["new_nested"],
            serde_json::json!("x")
        );
        assert_eq!(params.gdp.decay.extra["new_decay"], Value::Null);
        assert_eq!(serde_json::to_value(&params).unwrap(), value);
    }

    #[test]
    fn null_fields_keep_values_when_set() {
        let mut value: Value = serde_json::from_str(TINY_PARAMS).unwrap();
        value["q_lora_rank"] = serde_json::json!(64);
        value["yarn"] = serde_json::json!({"factor": 2.0});
        let params = ModelParams::from_json(&value.to_string()).unwrap();
        assert_eq!(params.q_lora_rank, Some(serde_json::json!(64)));
        assert_eq!(serde_json::to_value(&params).unwrap(), value);
    }

    #[test]
    fn missing_required_fields_are_errors() {
        let original: Value = serde_json::from_str(TINY_PARAMS).unwrap();
        let top_level = [
            "dim",
            "n_layers",
            "head_dim",
            "hidden_dim",
            "n_heads",
            "n_kv_heads",
            "rope_theta",
            "norm_eps",
            "vocab_size",
            "tied_embeddings",
            "max_position_embeddings",
            "nope",
            "ssmax_scaling",
            "lerope",
            "dsa",
            "moe",
            "hybrid_layer_pattern",
            "layer_naming_convention",
            "ffn_type",
            "squared_relu_tanh_clamp_scale",
            "unemb_logits_in_fp32",
            "gdp",
            "residual",
            "quantization",
        ];
        for field in top_level {
            let mut value = original.clone();
            value.as_object_mut().unwrap().remove(field);
            let error = ModelParams::from_json(&value.to_string()).unwrap_err();
            let message = error.to_string();
            assert!(
                message.contains("missing field") && message.contains(field),
                "{field}: {message}"
            );
        }
        let nested: [(&[&str], &str); 9] = [
            (&["moe"], "num_experts"),
            (&["moe"], "routed_scale"),
            (&["dsa"], "topk"),
            (&["gdp"], "num_householder"),
            (&["gdp", "decay"], "activation"),
            (&["residual", "wide_residual"], "num_residuals"),
            (&["residual", "wide_residual", "retention"], "max_forget"),
            (&["quantization"], "block_size_in"),
            (&["mtp", "dsa"], "head_dim"),
        ];
        for (path, field) in nested {
            let mut value = original.clone();
            let mut section = &mut value;
            for key in path {
                section = &mut section[*key];
            }
            section.as_object_mut().unwrap().remove(field);
            let message = ModelParams::from_json(&value.to_string())
                .unwrap_err()
                .to_string();
            assert!(
                message.contains("missing field") && message.contains(field),
                "{path:?}.{field}: {message}"
            );
        }
    }

    #[test]
    fn optional_sections_and_null_fields_may_be_absent() {
        let mut value: Value = serde_json::from_str(TINY_PARAMS).unwrap();
        let object = value.as_object_mut().unwrap();
        for field in [
            "vision_encoder",
            "mtp",
            "converted",
            "yarn",
            "ragged_attention",
        ] {
            object.remove(field);
        }
        let params = ModelParams::from_json(&value.to_string()).unwrap();
        assert!(params.vision_encoder.is_none() && params.mtp.is_none());
        assert!(params.converted.is_none());
    }

    #[test]
    fn wrong_types_are_errors() {
        for (field, bad) in [
            ("dim", serde_json::json!("32")),
            ("dim", serde_json::json!(-1)),
            ("dim", serde_json::json!(1.5)),
            ("norm_eps", serde_json::json!("small")),
            ("tied_embeddings", serde_json::json!(0)),
            ("hybrid_layer_pattern", serde_json::json!(5)),
            ("moe", serde_json::json!([])),
            ("dim", Value::Null),
        ] {
            let mut value: Value = serde_json::from_str(TINY_PARAMS).unwrap();
            value[field] = bad.clone();
            assert!(
                ModelParams::from_json(&value.to_string()).is_err(),
                "{field} = {bad}"
            );
        }
        assert!(ModelParams::from_json("[]").is_err());
        assert!(ModelParams::from_json("{").is_err());
        assert!(ModelParams::from_json("").is_err());
    }

    #[test]
    fn integers_are_accepted_for_floats() {
        let mut value: Value = serde_json::from_str(TINY_PARAMS).unwrap();
        value["rope_theta"] = serde_json::json!(10000);
        value["moe"]["routed_scale"] = serde_json::json!(3);
        let params = ModelParams::from_json(&value.to_string()).unwrap();
        assert_eq!(params.rope_theta, 10000.0);
        assert_eq!(params.moe.routed_scale, 3.0);
    }

    #[test]
    fn inconsistent_files_are_errors() {
        let check = |edit: &dyn Fn(&mut Value), needle: &str| {
            let mut value: Value = serde_json::from_str(TINY_PARAMS).unwrap();
            edit(&mut value);
            let message = ModelParams::from_json(&value.to_string())
                .unwrap_err()
                .to_string();
            assert!(message.contains(needle), "{message}");
        };
        check(&|v| v["n_layers"] = serde_json::json!(8), "n_layers");
        check(
            &|v| v["hybrid_layer_pattern"] = serde_json::json!("M-M*EMEMx"),
            "unknown symbol",
        );
        check(
            &|v| v["hybrid_layer_pattern"] = serde_json::json!("-MM*EMEM-"),
            "does not follow",
        );
        check(
            &|v| v["hybrid_layer_pattern"] = serde_json::json!("M--*EMEM-"),
            "does not follow",
        );
        check(
            &|v| v["hybrid_layer_pattern"] = serde_json::json!("ME-*EMEM-"),
            "does not follow",
        );
        check(
            &|v| v["dsa"]["sharing"] = serde_json::json!("off,full"),
            "dsa.sharing",
        );
        check(&|v| v["dim"] = serde_json::json!(0), "dim");
        check(
            &|v| v["quantization"]["block_size_in"] = serde_json::json!(0),
            "block_size_in",
        );
        check(
            &|v| v["moe"]["num_experts"] = serde_json::json!(4),
            "num_experts_per_tok",
        );
        check(
            &|v| v["moe"]["num_experts"] = serde_json::json!(0),
            "num_experts",
        );
    }

    /// Random byte edits of a valid file: the parser must return an error or a value, never panic.
    #[test]
    fn mutated_files_never_panic() {
        let good = TINY_PARAMS.as_bytes();
        let replacements = b"0123456789[]{}:,\"\\ -.eEnulltrue*M\0\xff";
        let mut state = 0x0BAD_5EED_u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut accepted = 0;
        for round in 0..5_000 {
            let mut bytes = good.to_vec();
            for _ in 0..1 + round % 3 {
                let position = next() % bytes.len();
                match next() % 3 {
                    0 => bytes[position] = replacements[next() % replacements.len()],
                    1 => {
                        bytes.remove(position);
                    }
                    _ => bytes.insert(position, replacements[next() % replacements.len()]),
                }
            }
            if let Ok(params) = ModelParams::parse(&bytes, Path::new("")) {
                accepted += 1;
                // Accepted values are consistent and usable.
                assert_eq!(params.layer_plan().num_sublayers(), params.n_layers);
                assert!(params.validate().is_ok());
            }
        }
        assert!(accepted > 0);
    }

    #[test]
    fn load_reports_the_path() {
        let error = ModelParams::load("/nonexistent/dir/params.json").unwrap_err();
        assert!(matches!(error, Error::Io { .. }));
        assert!(error.to_string().contains("params.json"));
    }

    #[test]
    fn empty_pattern_is_an_empty_plan() {
        let plan = LayerPlan::parse("").unwrap();
        assert_eq!(plan.num_sublayers(), 0);
        assert!(plan.blocks().is_empty());
    }
}
