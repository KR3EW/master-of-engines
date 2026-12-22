//! A rig for the trunk sublayers of the model's shape (GDP mixer, dense
//! feed-forward) through the production modules ([`crate::trunk_run::Trunk`])
//! with the products of a kernel tuning: the pass as the model records it,
//! and the same pass with every dispatch in a submission of its own (the
//! duration of every stage, by the label of its dispatch).
//!
//! Every pass starts from the same committed state (the rows of a pass are
//! discarded), so the stream words of two rigs with tunings of the standard
//! order are comparable word for word.

use crate::device::{Gpu, RunMode};
use crate::error::{Error, Result};
use crate::gdp::PassRow;
use crate::kernel_choice::KernelTuning;
use crate::kernelgen::WeightFormat;
use crate::kernels::{CostModel, Kernels};
use crate::synth::random_matrix;
use crate::trunk_run::{HostSublayer, Trunk, TrunkModel, TrunkOptions};
use crate::trunk_selftest::{SynthTrunk, synthetic_model, synthetic_streams};

/// The trunk sublayers of `pattern` (`M`: GDP mixer, `-`: dense
/// feed-forward) in the shape of the model with the integer formats of the
/// fast recipe: input projections in 4 bits, the GDP output projection in 6,
/// the feed-forward in 5.
pub fn fast_trunk_model(pattern: &str) -> Result<TrunkModel> {
    let cfg = SynthTrunk {
        gdp_format: WeightFormat::int_e4m4(4),
        ffn_format: WeightFormat::int_e4m4(5),
        ..SynthTrunk::nano(pattern)
    };
    let mut model = synthetic_model(&cfg)?;
    for (i, s) in model.sublayers.iter_mut().enumerate() {
        if let HostSublayer::Gdp(g) = s {
            g.wo = random_matrix(
                WeightFormat::int_e4m4(6),
                g.wo.rows,
                g.wo.cols,
                0x5EED + i as u64,
            );
        }
    }
    Ok(model)
}

struct Entry {
    stage: u32,
    whole: Trunk,
    split: Trunk,
}

/// One measured pass.
#[derive(Debug, Clone, PartialEq)]
pub struct TrunkOut {
    /// The stream words of the live rows after the pass.
    pub streams: Vec<u32>,
    /// Seconds of the pass.
    pub seconds: f64,
    /// Submissions of the pass.
    pub submissions: u32,
    /// Longest submission in seconds.
    pub longest_s: f64,
    /// Label and seconds of every submission (split recording).
    pub stages: Vec<(String, f64)>,
}

/// Trunk sublayers with the products of one tuning, recorded for the row
/// stages 1, 2 and 4.
pub struct TrunkRig {
    model: TrunkModel,
    entries: Vec<Entry>,
}

impl TrunkRig {
    /// Builds the sublayers of `model` with the products `tuning` names.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        model: &TrunkModel,
        tuning: &KernelTuning,
    ) -> Result<TrunkRig> {
        let cost = CostModel::default();
        // A dispatch estimate that fills most of the budget: every dispatch
        // gets a submission of its own.
        let apart = CostModel {
            seconds_per_dispatch: 0.6 * gpu.config().budget_s,
            ..cost
        };
        let mut entries: Vec<Entry> = Vec::new();
        let result = (|| -> Result<()> {
            for stage in [1u32, 2, 4] {
                let sk = tuning.stage_kernels(stage)?;
                let forms = tuning.forms_at(stage)?;
                let mut opts = TrunkOptions::new(stage);
                opts.store_update = false;
                let mut whole = Trunk::build_tuned(gpu, kernels, model, &opts, &cost, sk, &forms)?;
                if let Err(e) = whole.open(gpu, 0) {
                    whole.free(gpu);
                    return Err(e);
                }
                let mut split =
                    match Trunk::build_tuned(gpu, kernels, model, &opts, &apart, sk, &forms) {
                        Ok(t) => t,
                        Err(e) => {
                            whole.free(gpu);
                            return Err(e);
                        }
                    };
                if let Err(e) = split.open(gpu, 0) {
                    whole.free(gpu);
                    split.free(gpu);
                    return Err(e);
                }
                entries.push(Entry {
                    stage,
                    whole,
                    split,
                });
            }
            Ok(())
        })();
        if let Err(e) = result {
            for en in entries {
                en.whole.free(gpu);
                en.split.free(gpu);
            }
            return Err(e);
        }
        Ok(TrunkRig {
            model: model.clone(),
            entries,
        })
    }

    /// One pass of a chain of `live` rows on the smallest stage that holds
    /// them, as the model records it or split into its dispatches. The rows
    /// are discarded: every pass starts from the same state.
    pub fn run(&mut self, gpu: &mut Gpu, live: u32, split: bool) -> Result<TrunkOut> {
        let model = &self.model;
        let e = self
            .entries
            .iter_mut()
            .find(|e| e.stage >= live)
            .ok_or_else(|| Error::Range(format!("trunk rig: no stage for {live} rows")))?;
        let trunk = if split { &mut e.split } else { &mut e.whole };
        let chain: Vec<PassRow> = (0..live)
            .map(|i| PassRow {
                conversation: 0,
                parent: i.checked_sub(1),
            })
            .collect();
        for i in 0..live {
            trunk.write_streams(gpu, i, &synthetic_streams(model, 0x7000 + u64::from(i)))?;
        }
        let stats = trunk.forward(gpu, &chain, RunMode::Measured)?;
        let mut streams = Vec::new();
        for i in 0..live {
            streams.extend(trunk.read_streams(gpu, i)?.iter().map(|v| v.to_bits()));
        }
        trunk.discard();
        let stages = if split {
            stats
                .seconds
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    let label = trunk
                        .submission_labels
                        .get(i)
                        .map(|l| l.join("+"))
                        .unwrap_or_default();
                    (label, *s)
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(TrunkOut {
            streams,
            seconds: stats.total_s,
            submissions: stats.submissions,
            longest_s: stats.longest_s,
            stages,
        })
    }

    /// Weight bytes a pass reads.
    pub fn weight_bytes(&self) -> u64 {
        self.entries.first().map_or(0, |e| e.whole.weight_bytes())
    }

    /// Releases everything.
    pub fn free(self, gpu: &mut Gpu) {
        for e in self.entries {
            e.whole.free(gpu);
            e.split.free(gpu);
        }
    }
}
