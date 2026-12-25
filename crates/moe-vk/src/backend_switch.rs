//! Other kernels while the weights stay: what `moe tune` compares without a new start.
//!
//! Everything recorded with the old choice is dropped, so nothing of it can be measured by
//! mistake. Kernels that have not run alone twice yet need a further proof
//! ([`VkBackend::begin_proof`]) before anything is bundled; the device refuses them otherwise.

use super::{VkBackend, VkOptions};
use crate::error::{Error, Result};

impl VkBackend {
    /// Takes the kernels of the write path and the switches of the prompt path that keep the
    /// weights as they are from `to`. The conversations have to be closed. Returns whether the
    /// FP16 copies of the weights are made in another order from now on: both rounds of the
    /// proof have to make them ([`VkBackend::drop_prompt_path`]).
    pub fn switch_to(&mut self, to: &VkOptions) -> Result<bool> {
        if self.pending.is_some() || !self.convs.is_empty() || self.reads_prompt() {
            return Err(Error::Plan(
                "other kernels: close the conversations first".into(),
            ));
        }
        if self.memory.is_some() {
            return Err(Error::Plan(
                "other kernels: not with growing conversation memory".into(),
            ));
        }
        if to.prefill.expert_lean {
            self.gpu.check_small_f16()?;
        }
        if to.prefill.half_gdp || to.prefill.half_streams || to.prefill.half_experts {
            self.gpu.check_half_buffers()?;
        }
        if self.opts.prompt_original {
            return Err(Error::Plan(
                "other kernels: not with the original weights for prompts".into(),
            ));
        }
        let tuning = to
            .kernels
            .clone()
            .ok_or_else(|| Error::Plan("other kernels: none are named".into()))?;
        let from = self.opts.prefill.clone();
        let p = &mut self.opts.prefill;
        p.pdense_live = to.prefill.pdense_live;
        p.pdense_blocks = to.prefill.pdense_blocks;
        p.gdp_beside = to.prefill.gdp_beside;
        p.moe_beside = to.prefill.moe_beside;
        p.small_experts = to.prefill.small_experts;
        p.expert_space = to.prefill.expert_space;
        p.expert_lean = to.prefill.expert_lean;
        p.even_rows = to.prefill.even_rows;
        p.half_gdp = to.prefill.half_gdp;
        p.half_streams = to.prefill.half_streams;
        p.half_experts = to.prefill.half_experts;
        self.kernels.compiler.set_even_rows(p.even_rows);
        let copies = p.pdense_resident && from.pdense_blocks != p.pdense_blocks;
        // Gives the expert buffers new places, and with them every folded plan its end.
        if tuning != self.tuning
            && let Err(e) = self.set_kernel_tuning(tuning)
        {
            self.kernels.compiler.set_even_rows(from.even_rows);
            self.opts.prefill = from;
            return Err(e);
        }
        // Heads, chains and the prompt path keep pipelines too.
        self.warm_mode(false);
        self.drop_prompt_path(copies);
        Ok(copies)
    }

    /// Drops what is recorded for prompts, and with `copies` the FP16 copies of the weights. The
    /// next prompt makes them again.
    pub fn drop_prompt_path(&mut self, copies: bool) {
        if let Some(p) = self.prefill.take() {
            p.free(&mut self.gpu);
        }
        if copies && let Some(r) = self.resident.take() {
            r.free(&mut self.gpu);
        }
    }

    /// In a walk that writes down sources: the modules whose pipelines ran in `round`.
    pub fn modules_of_round(&self, round: u8) -> std::collections::BTreeSet<String> {
        let sources = self.kernels.compiler.recorded_sources();
        let Some(walk) = self.gpu.cache_walk() else {
            return Default::default();
        };
        let ran = walk.rounds.iter().filter(|(_, r)| **r >> round & 1 == 1);
        ran.filter_map(|(id, _)| walk.pipelines.get(*id as usize))
            .filter_map(|(number, _)| (*number as usize).checked_sub(1))
            .filter_map(|i| sources.get(i))
            .map(|s| s.module.clone())
            .collect()
    }

    /// Forgets in which rounds of a walk the kernels ran.
    pub fn forget_walk_rounds(&mut self) {
        self.gpu.forget_walk_rounds();
    }
}
