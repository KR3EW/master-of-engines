//! Kernel cache: from a [`KernelKey`] to a ready pipeline.

use crate::compile::Compiler;
use crate::device::{Gpu, PipelineId};
use crate::error::Result;
use crate::kernelgen::KernelKey;
use std::collections::HashMap;
use std::path::PathBuf;

/// Generates, translates and caches kernels for one device.
///
/// Every kernel is unique per key: asking twice for the same key returns the
/// same pipeline without generating or translating anything.
#[derive(Debug)]
pub struct Kernels {
    /// The GLSL translator with its SPIR-V cache.
    pub compiler: Compiler,
    /// Build the trunk's small kernels (read, paired read, mix, router, GDP
    /// state step) from their keys instead of the faster kernels with the
    /// same bits (see [`crate::trunk::pipeline`]); for comparisons.
    pub plain_trunk: bool,
    /// Kernels chosen by name in the kernel tuning, each with the bits of
    /// the kernel it replaces ([`crate::variant8`]); the default keeps the
    /// standard kernels.
    pub fast: crate::variant8::FastChoice,
    /// Leave out the copy of every sublayer output, which only a trace reads
    /// (set per recorded pass).
    pub skip_update: bool,
    /// Draft steps recorded in the order of [`crate::decode_order::draft`].
    pub ordered_drafts: u32,
    /// Blocks recorded with the routed product first (`moe_up` of a tuning).
    pub up_first_blocks: u32,
    /// Blocks recorded with the experts beside the projections (`expert_start` of a tuning).
    pub early_blocks: u32,
    /// GDP layers of the prompt path recorded with experts beside them
    /// ([`crate::prefill::run::PrefillOptions::experts_beside`]).
    pub early_prompt_layers: u32,
    /// What [`crate::prefill::f16::ensure_deterministic`] found with these kernels.
    pub(crate) matrix_test: Option<bool>,
    /// What `same_bits` of the sieve of the indexer found, by kernel.
    pub(crate) sieve_checked: HashMap<String, bool>,
    ids: HashMap<KernelKey, PipelineId>,
    /// Pipelines by what their source is made from ([`Kernels::made`]).
    made: HashMap<String, PipelineId>,
}

impl Kernels {
    /// Creates an empty cache; `cache_dir` enables the SPIR-V disk cache.
    pub fn new(cache_dir: Option<PathBuf>) -> Kernels {
        Kernels {
            compiler: Compiler::new(cache_dir),
            plain_trunk: false,
            fast: crate::variant8::FastChoice::default(),
            skip_update: false,
            ordered_drafts: 0,
            up_first_blocks: 0,
            early_blocks: 0,
            early_prompt_layers: 0,
            matrix_test: None,
            sieve_checked: HashMap::new(),
            ids: HashMap::new(),
            made: HashMap::new(),
        }
    }

    /// In a walk that writes down sources: every one, with the keys of its pipelines and what
    /// their dispatches had as push constants.
    pub fn recorded(&self, gpu: &Gpu) -> Vec<(crate::compile::KernelSource, Vec<String>)> {
        let sources = self.compiler.recorded_sources().into_iter();
        let mut out: Vec<_> = sources.map(|s| (s, Vec::new())).collect();
        let Some(walk) = gpu.cache_walk() else {
            return out;
        };
        let mut run = std::collections::HashSet::new();
        for (id, (number, key)) in (0..).zip(&walk.pipelines) {
            if let Some((source, keys)) = (*number as usize)
                .checked_sub(1)
                .and_then(|i| out.get_mut(i))
            {
                if let Some(uneven) = walk.uneven.get(&id) {
                    source.uneven |= uneven;
                    run.insert(source.module.clone());
                }
                // Pipelines keep the name of the kernel; which form of it this is, the source says.
                let form = crate::weight_loads::listed(&source.glsl);
                let key = format!("{key}{}", form.map_or("", |_| crate::weight_loads::MARK));
                if !keys.contains(&key) {
                    keys.push(key);
                }
            }
        }
        // Some kernels are made and then replaced by another one before anything is recorded with
        // them. In this form they need no place in the list: without one they stay as they are.
        out.retain(|(s, _)| {
            crate::weight_loads::listed(&s.glsl).is_none() || run.contains(&s.module)
        });
        out
    }

    /// Switches [`crate::fuse`] on or off and forgets every pipeline kept by the name of its
    /// kernel: the products have the same names either way. What is recorded has to be dropped
    /// by the caller.
    pub fn set_fuse(&mut self, on: bool) {
        if self.compiler.fuse() != on {
            self.compiler.set_fuse(on);
            self.ids.clear();
            self.made.clear();
        }
    }

    /// The same for [`crate::weight_loads`].
    pub fn set_weight_stream(&mut self, on: bool) {
        if self.compiler.weight_stream() != on {
            self.compiler.set_weight_stream(on);
            self.ids.clear();
            self.made.clear();
        }
    }

    /// Returns the pipeline of `key`, building it on first use.
    pub fn pipeline(&mut self, gpu: &mut Gpu, key: &KernelKey) -> Result<PipelineId> {
        if let Some(id) = self.ids.get(key) {
            return Ok(*id);
        }
        let glsl = key.glsl()?;
        let spirv = self.compiler.spirv(&glsl)?;
        let id = gpu.pipeline(&key.id(), &spirv)?;
        self.ids.insert(*key, id);
        Ok(id)
    }

    /// The pipeline `make` built from the same `parts` before, or builds it now. A prompt asks
    /// for the kernels of every layer again; writing their sources only to find the pipeline
    /// under the name took longer than all the rest of its recording. `parts` must hold
    /// everything the source and the wave size depend on.
    pub(crate) fn made(
        &mut self,
        gpu: &mut Gpu,
        parts: std::fmt::Arguments<'_>,
        make: impl FnOnce(&mut Gpu, &mut Kernels) -> Result<PipelineId>,
    ) -> Result<PipelineId> {
        // Changes the sources of kernels with matrix instructions, and can change while the
        // backend is open.
        let even = if self.compiler.even_rows() {
            "even "
        } else {
            ""
        };
        let parts = format!("{even}{parts}");
        if let Some(id) = self.made.get(&parts) {
            return Ok(*id);
        }
        let id = make(gpu, self)?;
        self.made.insert(parts, id);
        Ok(id)
    }

    /// Number of distinct kernels built so far.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether no kernel has been built yet.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }
}

/// Device values the planner estimates durations from. They are measured
/// values of a device, never constants of the engine; the defaults are
/// deliberately pessimistic so that an unmeasured device gets short
/// submissions.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostModel {
    /// Weight bytes a kernel reads per second.
    pub weight_bytes_per_s: f64,
    /// Fixed cost of one dispatch in seconds.
    pub seconds_per_dispatch: f64,
}

impl Default for CostModel {
    fn default() -> Self {
        CostModel {
            weight_bytes_per_s: 10e9,
            seconds_per_dispatch: 20e-6,
        }
    }
}

impl CostModel {
    /// Estimated seconds to read `bytes` of weights.
    pub fn seconds(&self, bytes: u64) -> f64 {
        bytes as f64 / self.weight_bytes_per_s
    }
}

/// Kernels for a unit test that translates generated sources, or a hint and `None`
/// without `glslc`. Checks of the source text stay outside of it and always run. The CI
/// job that installs `glslc` runs the same tests and refuses the hint.
#[cfg(test)]
pub(crate) fn for_test(test: &str) -> Option<Kernels> {
    let kernels = Kernels::new(None);
    if !kernels.compiler.glslc_available() {
        eprintln!("SKIP {test}: no `glslc` (install shaderc)");
        return None;
    }
    Some(kernels)
}
