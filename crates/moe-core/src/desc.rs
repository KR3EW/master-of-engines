//! The model as data: sublayer sequence, kinds and sizes, derived from `params.json`.
//!
//! Symbols in the documentation (`d`, `S`, `H`, `Dk`, ...) are the usual names of the sizes:
//! `d` model width, `S` residual streams, `H` heads, `Dk`/`Dv` key and value widths.

use moe_format::ModelParams;
use moe_format::params::{DsaParams, FfnKind, MixerKind};

use crate::error::{Error, Result};

/// Kind of a sublayer (one symbol of `hybrid_layer_pattern`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SublayerKind {
    /// `M`: recurrent Gated DeltaProduct mixer.
    Gdp,
    /// `*`: sparse multi-query attention with indexer.
    Attention,
    /// `-`: dense feed-forward.
    Dense,
    /// `E`: latent shortcut mixture of experts.
    Moe,
}

/// One sublayer of the trunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sublayer {
    /// What it computes.
    pub kind: SublayerKind,
    /// Position in the pattern. Golden values and traces are indexed by this number.
    pub position: usize,
    /// The index `i` in the tensor names `layers.<i>.…`. Equals `position` except for a MoE
    /// sublayer, whose tensors live under the index of the mixer in front of it.
    pub tensor_index: usize,
    /// Index of the block (mixer plus optional feed-forward) the sublayer belongs to.
    pub block: usize,
    /// Index among the sublayers of the same kind (0 for the first GDP mixer, ...). This is the
    /// index into the per-kind arrays of a conversation state.
    pub slot: usize,
}

/// One block: a mixer and at most one feed-forward.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDesc {
    /// Pattern position of the mixer.
    pub mixer: usize,
    /// Pattern position of the feed-forward, if the block has one.
    pub ffn: Option<usize>,
}

/// Sizes of a GDP mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdpDesc {
    /// `H`: heads.
    pub heads: usize,
    /// `Dk`: key and query width per head.
    pub key_dim: usize,
    /// `Dv`: value width per head.
    pub value_dim: usize,
    /// `J`: Householder steps per token.
    pub householder: usize,
    /// `K`: taps of the causal convolution.
    pub kernel: usize,
}

impl GdpDesc {
    /// Length of the query projection, `H·Dk`.
    pub fn q_len(&self) -> usize {
        self.heads * self.key_dim
    }

    /// Length of the key projection, `H·J·Dk`.
    pub fn k_len(&self) -> usize {
        self.heads * self.householder * self.key_dim
    }

    /// Length of the value projection, `H·J·Dv`.
    pub fn v_len(&self) -> usize {
        self.heads * self.householder * self.value_dim
    }

    /// `C`: channels of the convolution, `[q0 | k0 | v0]`.
    pub fn channels(&self) -> usize {
        self.q_len() + self.k_len() + self.v_len()
    }

    /// Number of values of the matrix state `Z`, `H·Dv·Dk`.
    pub fn state_len(&self) -> usize {
        self.heads * self.value_dim * self.key_dim
    }

    /// Number of values of the convolution window, `(K−1)·C`.
    pub fn window_len(&self) -> usize {
        (self.kernel - 1) * self.channels()
    }
}

/// Sizes of a sparse attention mixer and its indexer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttnDesc {
    /// `A`: query heads.
    pub heads: usize,
    /// `Da`: head width (one shared key/value head).
    pub head_dim: usize,
    /// `I`: indexer heads.
    pub indexer_heads: usize,
    /// `Di`: indexer head width.
    pub indexer_dim: usize,
    /// `k_idx`: number of positions the indexer selects.
    pub topk: usize,
    /// Epsilon of the indexer's layer norms.
    pub indexer_eps: f32,
}

/// Sizes of the mixture of experts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MoeDesc {
    /// `E`: routed experts.
    pub experts: usize,
    /// `k_e`: experts per token.
    pub top_k: usize,
    /// `L`: latent width.
    pub latent: usize,
    /// `M`: inner width of a routed expert.
    pub hidden: usize,
    /// Inner width of the shared expert, `num_shared_experts · M`.
    pub shared_hidden: usize,
    /// `ρ`: scale of the routed weights.
    pub routed_scale: f32,
}

/// The MTP draft block.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MtpDesc {
    /// Number of draft steps the block was trained for.
    pub depth: usize,
    /// Sizes of its attention (own rows, own indexer).
    pub attn: AttnDesc,
}

/// Everything about the model that follows from `params.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelDesc {
    /// `d`: model width.
    pub dim: usize,
    /// `V`: vocabulary size.
    pub vocab: usize,
    /// `S`: residual streams.
    pub streams: usize,
    /// `ε`: RMSNorm epsilon.
    pub norm_eps: f32,
    /// `c`: clamp scale of the activation.
    pub act_clamp: f32,
    /// `φ`: maximum forget of a stream write.
    pub max_forget: f32,
    /// `F`: inner width of a dense feed-forward.
    pub dense_hidden: usize,
    /// GDP sizes.
    pub gdp: GdpDesc,
    /// Attention sizes.
    pub attn: AttnDesc,
    /// MoE sizes.
    pub moe: MoeDesc,
    /// The sublayers in pattern order.
    pub sublayers: Vec<Sublayer>,
    /// The blocks in order.
    pub blocks: Vec<BlockDesc>,
    /// The MTP block, if the checkpoint has one.
    pub mtp: Option<MtpDesc>,
}

fn unsupported(field: &str, message: impl Into<String>) -> Error {
    Error::Unsupported {
        field: field.to_string(),
        message: message.into(),
    }
}

fn require_str(field: &str, found: &str, expected: &str) -> Result<()> {
    if found == expected {
        Ok(())
    } else {
        Err(unsupported(
            field,
            format!("is {found:?}, the specification covers only {expected:?}"),
        ))
    }
}

fn require(field: &str, ok: bool, message: &str) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(unsupported(field, message))
    }
}

fn attn_desc(heads: usize, head_dim: usize, dsa: &DsaParams) -> AttnDesc {
    AttnDesc {
        heads,
        head_dim,
        indexer_heads: dsa.n_heads,
        indexer_dim: dsa.head_dim,
        topk: dsa.topk,
        indexer_eps: dsa.norm_eps as f32,
    }
}

impl ModelDesc {
    /// Derives the description and refuses every setting the forward pass of this engine
    /// does not cover (for example another mixer pattern rule, another decay bound or
    /// another indexer sharing mode).
    pub fn from_params(params: &ModelParams) -> Result<Self> {
        params.validate().map_err(|m| unsupported("params", m))?;
        require_str(
            "layer_naming_convention",
            &params.layer_naming_convention,
            "megatron",
        )?;
        require_str("ffn_type", &params.ffn_type, "squared_relu")?;
        require_str("nope", &params.nope, "nope")?;
        require_str(
            "moe.renorm_strategy",
            &params.moe.renorm_strategy,
            "NORMALIZED_SIGMOID",
        )?;
        require_str(
            "moe.router_bias_space",
            &params.moe.router_bias_space,
            "score",
        )?;
        require_str("gdp.output_gate", &params.gdp.output_gate, "mamba2")?;
        require_str(
            "gdp.decay.activation",
            &params.gdp.decay.activation,
            "softplus",
        )?;
        require(
            "moe.shortcut_moe_pos1",
            params.moe.shortcut_moe_pos1,
            "must be true",
        )?;
        require(
            "moe.expert_latent_rms_norm",
            params.moe.expert_latent_rms_norm,
            "must be true",
        )?;
        require("tied_embeddings", !params.tied_embeddings, "must be false")?;
        require(
            "gdp.n_qk_heads",
            params.gdp.n_qk_heads == params.gdp.n_v_heads,
            "must equal gdp.n_v_heads",
        )?;
        require(
            "gdp.decay.lower_bound",
            params
                .gdp
                .decay
                .lower_bound
                .as_ref()
                .is_none_or(|v| v.is_null()),
            "a lower bound of the decay is not specified",
        )?;
        require(
            "n_kv_heads",
            params.n_kv_heads == 1,
            "only one shared key/value head is specified",
        )?;
        require(
            "gdp.conv_kernel_size",
            params.gdp.conv_kernel_size >= 1,
            "must be at least 1",
        )?;
        require(
            "moe.num_shared_experts",
            params.moe.num_shared_experts >= 1,
            "must be at least 1",
        )?;
        for (field, value) in [
            ("hidden_dim", params.hidden_dim),
            ("n_heads", params.n_heads),
            ("head_dim", params.head_dim),
            ("gdp.n_qk_heads", params.gdp.n_qk_heads),
            ("gdp.qk_head_dim", params.gdp.qk_head_dim),
            ("gdp.v_head_dim", params.gdp.v_head_dim),
            ("gdp.num_householder", params.gdp.num_householder),
            ("dsa.n_heads", params.dsa.n_heads),
            ("dsa.head_dim", params.dsa.head_dim),
            ("dsa.topk", params.dsa.topk),
            ("moe.num_experts_per_tok", params.moe.num_experts_per_tok),
            ("moe.expert_latent_dim", params.moe.expert_latent_dim),
            ("moe.expert_hidden_dim", params.moe.expert_hidden_dim),
        ] {
            require(field, value > 0, "must not be zero")?;
        }

        let plan = params.layer_plan();
        let sharing = params.dsa.sharing_per_sublayer();
        let mut sublayers = Vec::with_capacity(params.n_layers);
        let mut blocks = Vec::with_capacity(plan.blocks().len());
        let mut slots = [0usize; 4];
        let mut push = |kind: SublayerKind, position: usize, tensor_index: usize, block: usize| {
            let slot = &mut slots[kind as usize];
            sublayers.push(Sublayer {
                kind,
                position,
                tensor_index,
                block,
                slot: *slot,
            });
            *slot += 1;
        };
        for (index, block) in plan.blocks().iter().enumerate() {
            let p = block.mixer_index;
            let kind = match block.mixer {
                MixerKind::Gdp => SublayerKind::Gdp,
                MixerKind::SparseAttention => SublayerKind::Attention,
            };
            push(kind, p, p, index);
            let ffn = match block.ffn {
                FfnKind::None => None,
                FfnKind::Dense { index: q } => {
                    push(SublayerKind::Dense, q, q, index);
                    Some(q)
                }
                FfnKind::Moe => {
                    push(SublayerKind::Moe, p + 1, p, index);
                    Some(p + 1)
                }
            };
            blocks.push(BlockDesc { mixer: p, ffn });
        }
        require(
            "hybrid_layer_pattern",
            sublayers.len() == params.n_layers
                && sublayers.iter().enumerate().all(|(i, s)| s.position == i),
            "does not describe n_layers consecutive sublayers",
        )?;
        if let Some(sharing) = sharing {
            for sublayer in &sublayers {
                let expected = if sublayer.kind == SublayerKind::Attention {
                    "full"
                } else {
                    "off"
                };
                if sharing.get(sublayer.position).copied() != Some(expected) {
                    return Err(unsupported(
                        "dsa.sharing",
                        format!(
                            "sublayer {} must be {expected:?}; other modes are not specified",
                            sublayer.position
                        ),
                    ));
                }
            }
        }

        let mtp = match &params.mtp {
            None => None,
            Some(mtp) => {
                require_str("mtp.norm_strategy", &mtp.norm_strategy, "megatron")?;
                require("mtp.shortcut_moe", mtp.shortcut_moe, "must be true")?;
                require("mtp.is_moe", mtp.is_moe, "must be true")?;
                require("mtp.n_layers", mtp.n_layers == 1, "must be 1")?;
                Some(MtpDesc {
                    depth: mtp.depth,
                    attn: attn_desc(params.n_heads, params.head_dim, &mtp.dsa),
                })
            }
        };

        Ok(ModelDesc {
            dim: params.dim,
            vocab: params.vocab_size,
            streams: params.residual.wide_residual.num_residuals,
            norm_eps: params.norm_eps as f32,
            act_clamp: params.squared_relu_tanh_clamp_scale as f32,
            max_forget: params.residual.wide_residual.retention.max_forget as f32,
            dense_hidden: params.hidden_dim,
            gdp: GdpDesc {
                heads: params.gdp.n_qk_heads,
                key_dim: params.gdp.qk_head_dim,
                value_dim: params.gdp.v_head_dim,
                householder: params.gdp.num_householder,
                kernel: params.gdp.conv_kernel_size,
            },
            attn: attn_desc(params.n_heads, params.head_dim, &params.dsa),
            moe: MoeDesc {
                experts: params.moe.num_experts,
                top_k: params.moe.num_experts_per_tok,
                latent: params.moe.expert_latent_dim,
                hidden: params.moe.expert_hidden_dim,
                shared_hidden: params.moe.num_shared_experts * params.moe.expert_hidden_dim,
                routed_scale: params.moe.routed_scale as f32,
            },
            sublayers,
            blocks,
            mtp,
        })
    }

    /// Number of sublayers of a kind.
    pub fn count(&self, kind: SublayerKind) -> usize {
        self.sublayers.iter().filter(|s| s.kind == kind).count()
    }

    /// The sublayers of a kind, in pattern order (the order of their `slot`).
    pub fn of_kind(&self, kind: SublayerKind) -> impl Iterator<Item = &Sublayer> {
        self.sublayers.iter().filter(move |s| s.kind == kind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `params.json` with the keys of the tiny checkpoint.
    pub(crate) fn tiny_params_json(pattern: &str, sharing: &str) -> String {
        format!(
            r#"{{"dim":32,"n_layers":{n},"head_dim":256,"hidden_dim":64,"n_heads":2,"n_kv_heads":1,
            "rope_theta":10000.0,"norm_eps":1e-05,"vocab_size":262144,"tied_embeddings":false,
            "max_position_embeddings":1048576,"nope":"nope","ssmax_scaling":false,"lerope":false,
            "dsa":{{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,
              "ssmax_scaling":false,"norm_eps":1e-06,"sharing":"{sharing}","fp8_indexer":true,
              "fp8_kv_cache":true}},
            "moe":{{"expert_parallel":1,"expert_model_parallel":1,"route_every_n":1,
              "first_k_dense_replace":0,"num_experts":16,"num_experts_per_tok":10,
              "num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":3.16,
              "expert_hidden_dim":64,"num_shared_experts":1,"expert_latent_dim":32,
              "expert_latent_rms_norm":true,"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4",
              "renorm_strategy":"NORMALIZED_SIGMOID","use_load_balancing_bias":true,
              "router_bias_space":"score"}},
            "mtp":{{"n_layers":1,"depth":3,"target_activation_layers":"-1",
              "norm_strategy":"megatron","is_moe":true,"nope":"nope","shortcut_moe":true,
              "dsa":{{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,
                "ssmax_scaling":false,"norm_eps":1e-06,"sharing":null,"fp8_indexer":true,
                "fp8_kv_cache":false}}}},
            "hybrid_layer_pattern":"{pattern}","layer_naming_convention":"megatron",
            "ffn_type":"squared_relu","squared_relu_tanh_clamp_scale":16.0,
            "unemb_logits_in_fp32":true,
            "gdp":{{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":128,"v_head_dim":64,
              "conv_kernel_size":4,"output_gate":"mamba2",
              "decay":{{"activation":"softplus","lower_bound":null}},"num_householder":3}},
            "residual":{{"residual_discount":null,"wide_residual":{{"num_residuals":3,
              "wide_embedding":false,"write_init_scale":0.01,
              "retention":{{"init":0.999,"max_forget":0.1}}}}}},
            "quantization":{{"qscheme_act":"BLOCK","qformat_weight":"fp8_e4m3","qdynamic_act":true,
              "qscheme_weight":"BLOCK","use_ue8m0_for_qscales":true,"block_size_out":1,
              "block_size_in":32,"quantize_kv_a":false,"qformat_act":"fp8_e4m3",
              "quantize_attn_projections":true,"quantize_indexer_q_projection":true}}}}"#,
            n = pattern.chars().count(),
        )
    }

    const TINY_SHARING: &str = "off,off,off,full,off,off,off,off,off";

    #[test]
    fn tiny_pattern() {
        let params = ModelParams::from_json(&tiny_params_json("M-M*EMEM-", TINY_SHARING)).unwrap();
        let desc = ModelDesc::from_params(&params).unwrap();
        use SublayerKind::*;
        let kinds: Vec<_> = desc.sublayers.iter().map(|s| s.kind).collect();
        assert_eq!(
            kinds,
            [Gdp, Dense, Gdp, Attention, Moe, Gdp, Moe, Gdp, Dense]
        );
        let tensor_index: Vec<_> = desc.sublayers.iter().map(|s| s.tensor_index).collect();
        assert_eq!(tensor_index, [0, 1, 2, 3, 3, 5, 5, 7, 8]);
        let slots: Vec<_> = desc.sublayers.iter().map(|s| s.slot).collect();
        assert_eq!(slots, [0, 0, 1, 0, 0, 2, 1, 3, 1]);
        let blocks: Vec<_> = desc.blocks.iter().map(|b| (b.mixer, b.ffn)).collect();
        assert_eq!(
            blocks,
            [
                (0, Some(1)),
                (2, None),
                (3, Some(4)),
                (5, Some(6)),
                (7, Some(8))
            ]
        );
        assert_eq!(desc.gdp.channels(), 1408);
        assert_eq!(desc.gdp.state_len(), 2 * 64 * 128);
        assert_eq!(desc.count(Gdp), 4);
        assert_eq!(desc.mtp.unwrap().depth, 3);
        assert_eq!(desc.moe.routed_scale, 3.16);
    }

    #[test]
    fn refuses_what_the_specification_does_not_cover() {
        let good = tiny_params_json("M-M*EMEM-", TINY_SHARING);
        for (from, to, field) in [
            ("\"squared_relu\"", "\"swiglu\"", "ffn_type"),
            ("\"score\"", "\"logit\"", "moe.router_bias_space"),
            ("\"mamba2\"", "\"none\"", "gdp.output_gate"),
            ("\"n_kv_heads\":1", "\"n_kv_heads\":2", "n_kv_heads"),
            ("off,off,off,full", "off,off,off,shared", "dsa.sharing"),
            (
                "\"lower_bound\":null",
                "\"lower_bound\":-3.0",
                "gdp.decay.lower_bound",
            ),
            (
                "\"tied_embeddings\":false",
                "\"tied_embeddings\":true",
                "tied_embeddings",
            ),
        ] {
            let json = good.replace(from, to);
            assert_ne!(json, good, "{field}");
            let params = ModelParams::from_json(&json).unwrap();
            match ModelDesc::from_params(&params) {
                Err(Error::Unsupported { field: found, .. }) => assert_eq!(found, field),
                other => panic!("{field}: {other:?}"),
            }
        }
    }
}
