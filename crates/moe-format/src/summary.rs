//! Checkpoint statistics: tensor counts, parameters, bytes by format and group, and the bytes a
//! decoder has to read from memory for one token.
//!
//! Everything is computed from headers and `params.json`; tensor data is not touched. That makes
//! the summary work on header-only placeholder files too
//! (see [`write_header_placeholder`](crate::testing::write_header_placeholder)).

use std::collections::BTreeMap;

use serde::Serialize;

use crate::mistral::{Group, MistralCheckpoint, Stack, TensorKey, TensorKind, classify};
use crate::safetensors::Dtype;
use crate::weights::{WeightFormat, WeightView};

/// One weight file.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FileSummary {
    /// File name without directory.
    pub name: String,
    /// File size in bytes.
    pub file_bytes: u64,
    /// Length of the JSON header in bytes.
    pub header_bytes: u64,
    /// Length of the data section in bytes.
    pub data_bytes: u64,
    /// Number of tensors.
    pub tensors: usize,
}

/// Totals for one stored dtype.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct DtypeSummary {
    /// The dtype.
    pub dtype: Dtype,
    /// Number of stored tensors.
    pub tensors: usize,
    /// Number of stored elements.
    pub elements: u64,
    /// Stored bytes.
    pub bytes: u64,
}

/// Totals for one weight format (see [`WeightFormat::label`]).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct FormatSummary {
    /// Format label.
    pub format: String,
    /// Number of stored tensors, scale tensors included.
    pub tensors: usize,
    /// Number of parameters (logical weight elements; scales are not parameters).
    pub parameters: u64,
    /// Bytes of the weight tensors.
    pub weight_bytes: u64,
    /// Bytes of the scale tensors.
    pub scale_bytes: u64,
}

/// Totals for one accounting group.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct GroupSummary {
    /// The group.
    pub group: Group,
    /// Human readable label of the group.
    pub label: &'static str,
    /// Number of stored tensors, scale tensors included.
    pub tensors: usize,
    /// Number of parameters.
    pub parameters: u64,
    /// Bytes of the weight tensors.
    pub weight_bytes: u64,
    /// Bytes of the scale tensors.
    pub scale_bytes: u64,
    /// `weight_bytes + scale_bytes`.
    pub bytes: u64,
}

/// Bytes read for one draft step of the MTP head.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct MtpStepBytes {
    /// Dense part of the MTP head as stored, block scales excluded.
    pub dense_bytes: u64,
    /// Top-k routed experts of the MTP head including their block scales.
    pub expert_bytes: u64,
    /// The output head, which every draft step reads again.
    pub head_bytes: u64,
    /// Sum of the three.
    pub total_bytes: u64,
}

/// Weight bytes a decoder reads from memory to produce one token.
///
/// The model is: every dense weight of the trunk and the whole output head are read once per
/// token, of the routed experts only the top-k per mixture-of-experts sublayer, and one row of
/// the embedding table. State and activations are not counted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct PerToken {
    /// Experts selected per token and sublayer (`moe.num_experts_per_tok`).
    pub experts_per_token: usize,
    /// Number of mixture-of-experts sublayers in the trunk.
    pub moe_layers: usize,
    /// Bytes of the selected experts, block scales included.
    pub expert_bytes: u64,
    /// Bytes of the dense trunk as stored, block scales excluded. The `F32` scale tensors
    /// describe a grid and are not needed to compute from the stored `BF16` values.
    pub trunk_bytes: u64,
    /// Bytes of the scale tensors of the dense trunk (not part of `total_bytes`).
    pub trunk_scale_bytes: u64,
    /// Bytes of the output head.
    pub head_bytes: u64,
    /// Bytes of one embedding row.
    pub embedding_row_bytes: u64,
    /// `expert_bytes + trunk_bytes + head_bytes + embedding_row_bytes`.
    pub total_bytes: u64,
    /// Parameters behind `total_bytes`, without the embedding row.
    pub parameters_read: u64,
    /// The dense trunk if every weight that ships with FP8 scales is held as FP8 instead: one
    /// byte per weight plus one byte per block scale; all other weights as stored.
    pub trunk_bytes_fp8: u64,
    /// `total_bytes` with `trunk_bytes_fp8` in place of `trunk_bytes`.
    pub total_bytes_fp8: u64,
    /// Extra bytes for one MTP draft step, if the checkpoint has an MTP head.
    pub mtp_step: Option<MtpStepBytes>,
}

/// Statistics of a checkpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Summary {
    /// The weight files.
    pub files: Vec<FileSummary>,
    /// Number of stored tensors.
    pub tensors: usize,
    /// Sum of all tensor bytes.
    pub data_bytes: u64,
    /// Sum of the file sizes.
    pub file_bytes: u64,
    /// Number of parameters of everything stored.
    pub parameters: u64,
    /// Number of parameters of the text model: without MTP head and without image branch.
    pub text_parameters: u64,
    /// Totals per stored dtype.
    pub by_dtype: Vec<DtypeSummary>,
    /// Totals per weight format.
    pub by_format: Vec<FormatSummary>,
    /// Totals per accounting group, in the order of [`Group::ALL`], empty groups omitted.
    pub by_group: Vec<GroupSummary>,
    /// Bytes read per token.
    pub per_token: PerToken,
    /// Number of deviations between stored tensors and `params.json`.
    pub layout_issue_count: usize,
    /// The first deviations as text (at most [`Summary::MAX_LISTED_ISSUES`]).
    pub layout_issues: Vec<String>,
}

#[derive(Default)]
struct Tally {
    tensors: usize,
    parameters: u64,
    weight_bytes: u64,
    scale_bytes: u64,
    /// Bytes if weights with FP8 scales were stored as FP8 codes plus E8M0 scales.
    fp8_bytes: u64,
}

impl Summary {
    /// Upper limit for [`Summary::layout_issues`].
    pub const MAX_LISTED_ISSUES: usize = 20;

    /// Computes the statistics of a checkpoint from its headers and `params.json`.
    pub fn new(checkpoint: &MistralCheckpoint) -> Self {
        let catalog = checkpoint.catalog();
        let plan = checkpoint.plan();
        let params = checkpoint.params();

        let files = catalog
            .files()
            .iter()
            .map(|file| FileSummary {
                name: file
                    .path()
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                file_bytes: file.file_len(),
                header_bytes: file.header_len(),
                data_bytes: file.data_len(),
                tensors: file.tensors().len(),
            })
            .collect();

        let mut dtypes: BTreeMap<Dtype, DtypeSummary> = BTreeMap::new();
        let mut formats: BTreeMap<String, Tally> = BTreeMap::new();
        let mut groups: BTreeMap<Group, Tally> = BTreeMap::new();
        // Per sublayer with routed experts: (number of experts, parameters, bytes with scales).
        let mut experts: BTreeMap<(Stack, usize), (u64, u64, u64)> = BTreeMap::new();

        for tensor in catalog.iter() {
            let bytes = tensor.data().len() as u64;
            let entry = dtypes.entry(tensor.dtype()).or_insert(DtypeSummary {
                dtype: tensor.dtype(),
                tensors: 0,
                elements: 0,
                bytes: 0,
            });
            entry.tensors += 1;
            entry.elements += tensor.num_elements() as u64;
            entry.bytes += bytes;

            let classified = classify(tensor.name());
            let group = classified
                .map(|(key, _)| Group::of(&key, plan))
                .unwrap_or(Group::Unknown);
            let group_tally = groups.entry(group).or_default();
            group_tally.tensors += 1;

            let kind = classified
                .map(|(_, kind)| kind)
                .unwrap_or(TensorKind::Weight);
            match kind {
                TensorKind::Mxfp4Scale | TensorKind::Fp8Scale => {
                    group_tally.scale_bytes += bytes;
                    let label = if kind == TensorKind::Mxfp4Scale {
                        WeightFormat::Mxfp4.label()
                    } else {
                        WeightFormat::Bf16Fp8Grid { block: 0 }.label()
                    };
                    let format_tally = formats.entry(label).or_default();
                    format_tally.tensors += 1;
                    format_tally.scale_bytes += bytes;
                    if let Some((TensorKey::Expert { stack, layer, .. }, _)) = classified {
                        experts.entry((stack, layer)).or_default().2 += bytes;
                    }
                }
                TensorKind::Weight => {
                    // A weight whose scales do not fit is still counted, by its plain dtype.
                    let (format, parameters) = match WeightView::new(catalog, tensor.name()) {
                        Ok(view) => (view.format(), view.num_elements() as u64),
                        Err(_) => (
                            WeightFormat::Other(tensor.dtype()),
                            tensor.num_elements() as u64,
                        ),
                    };
                    let fp8_bytes = match format {
                        WeightFormat::Bf16Fp8Grid { block } if block > 0 => {
                            parameters + parameters / block as u64
                        }
                        _ => bytes,
                    };
                    group_tally.parameters += parameters;
                    group_tally.weight_bytes += bytes;
                    group_tally.fp8_bytes += fp8_bytes;
                    let format_tally = formats.entry(format.label()).or_default();
                    format_tally.tensors += 1;
                    format_tally.parameters += parameters;
                    format_tally.weight_bytes += bytes;
                    if let Some((
                        TensorKey::Expert {
                            stack, layer, proj, ..
                        },
                        _,
                    )) = classified
                    {
                        let entry = experts.entry((stack, layer)).or_default();
                        if proj == crate::mistral::ExpertProj::W1 {
                            entry.0 += 1;
                        }
                        entry.1 += parameters;
                        entry.2 += bytes;
                    }
                }
            }
        }

        let by_group: Vec<GroupSummary> = Group::ALL
            .iter()
            .filter_map(|group| {
                let tally = groups.get(group)?;
                Some(GroupSummary {
                    group: *group,
                    label: group.label(),
                    tensors: tally.tensors,
                    parameters: tally.parameters,
                    weight_bytes: tally.weight_bytes,
                    scale_bytes: tally.scale_bytes,
                    bytes: tally.weight_bytes + tally.scale_bytes,
                })
            })
            .collect();
        let by_format = formats
            .into_iter()
            .map(|(format, tally)| FormatSummary {
                format,
                tensors: tally.tensors,
                parameters: tally.parameters,
                weight_bytes: tally.weight_bytes,
                scale_bytes: tally.scale_bytes,
            })
            .collect();

        let group_sum = |select: &dyn Fn(Group) -> bool, field: &dyn Fn(&Tally) -> u64| -> u64 {
            groups
                .iter()
                .filter(|(group, _)| select(**group))
                .map(|(_, tally)| field(tally))
                .sum()
        };
        let one = |group: Group, field: &dyn Fn(&Tally) -> u64| -> u64 {
            groups.get(&group).map(field).unwrap_or(0)
        };

        // Top-k experts: k times the average expert of each sublayer (all experts of a sublayer
        // have the same size in practice, so the division is exact).
        let top_k = params.moe.num_experts_per_tok as u64;
        let top_k_of = |stack: Stack| -> (usize, u64, u64) {
            let mut layers = 0;
            let mut parameters = 0;
            let mut bytes = 0;
            for ((_, _), (count, layer_parameters, layer_bytes)) in
                experts.iter().filter(|((s, _), _)| *s == stack)
            {
                if *count > 0 {
                    layers += 1;
                    let k = top_k.min(*count);
                    parameters += layer_parameters * k / count;
                    bytes += layer_bytes * k / count;
                }
            }
            (layers, parameters, bytes)
        };
        let (moe_layers, expert_parameters, expert_bytes) = top_k_of(Stack::Main);

        let trunk_bytes = group_sum(&Group::is_dense_trunk, &|t| t.weight_bytes);
        let trunk_scale_bytes = group_sum(&Group::is_dense_trunk, &|t| t.scale_bytes);
        let trunk_bytes_fp8 = group_sum(&Group::is_dense_trunk, &|t| t.fp8_bytes);
        let trunk_parameters = group_sum(&Group::is_dense_trunk, &|t| t.parameters);
        let head_bytes = one(Group::OutputHead, &|t| t.weight_bytes);
        let head_parameters = one(Group::OutputHead, &|t| t.parameters);
        let embedding_row_bytes = catalog
            .get(&TensorKey::TokenEmbedding.name())
            .map(|tensor| match tensor.shape().first() {
                Some(&rows) if rows > 0 => (tensor.data().len() / rows) as u64,
                _ => 0,
            })
            .unwrap_or(0);

        let mtp_step = groups.contains_key(&Group::MtpDense).then(|| {
            let dense_bytes = one(Group::MtpDense, &|t| t.weight_bytes);
            let (_, _, expert_bytes) = top_k_of(Stack::Mtp);
            MtpStepBytes {
                dense_bytes,
                expert_bytes,
                head_bytes,
                total_bytes: dense_bytes + expert_bytes + head_bytes,
            }
        });

        let per_token = PerToken {
            experts_per_token: params.moe.num_experts_per_tok,
            moe_layers,
            expert_bytes,
            trunk_bytes,
            trunk_scale_bytes,
            head_bytes,
            embedding_row_bytes,
            total_bytes: expert_bytes + trunk_bytes + head_bytes + embedding_row_bytes,
            parameters_read: expert_parameters + trunk_parameters + head_parameters,
            trunk_bytes_fp8,
            total_bytes_fp8: expert_bytes + trunk_bytes_fp8 + head_bytes + embedding_row_bytes,
            mtp_step,
        };

        let issues = checkpoint.check_layout();

        Summary {
            files,
            tensors: catalog.len(),
            data_bytes: catalog.data_bytes(),
            file_bytes: catalog.file_bytes(),
            parameters: group_sum(&|_| true, &|t| t.parameters),
            text_parameters: group_sum(&Group::is_text_model, &|t| t.parameters),
            by_dtype: dtypes.into_values().collect(),
            by_format,
            by_group,
            per_token,
            layout_issue_count: issues.len(),
            layout_issues: issues
                .iter()
                .take(Self::MAX_LISTED_ISSUES)
                .map(|issue| issue.to_string())
                .collect(),
        }
    }

    /// The totals of one group, if the checkpoint has tensors in it.
    pub fn group(&self, group: Group) -> Option<&GroupSummary> {
        self.by_group.iter().find(|g| g.group == group)
    }
}
