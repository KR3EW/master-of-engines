//! Other kernels while the weights stay: what `moe tune` compares without a new start.
//!
//! Everything recorded with the old choice is dropped, so nothing of it can be measured by
//! mistake. Kernels that have not run alone twice yet need a further proof
//! ([`VkBackend::begin_proof`]) before anything is bundled; the device refuses them otherwise.

use super::{VkBackend, VkOptions};
use crate::error::{Error, Result};
use crate::model::DeviceModel;

impl VkBackend {
    /// Takes the kernels of the write path and the switches of the prompt path that keep the
    /// weights as they are from `to`. The conversations have to be closed. Returns whether the
    /// FP16 copies of the weights are made in another order from now on: both rounds of the
    /// proof have to make them ([`VkBackend::drop_prompt_path`]). Copies of the original weights
    /// ([`VkOptions::prompt_original`]) are written again here instead, from the weight files.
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
        // The memory plan of the start counts one of the two sizes.
        if to.prefill.compact_experts != self.opts.prefill.compact_experts
            || (to.prefill.compact_experts
                && to.prefill.expert_space != self.opts.prefill.expert_space)
        {
            return Err(Error::Plan("compact_experts needs a new start".into()));
        }
        to.prefill.check_compact()?;
        if to.prefill.half_gdp || to.prefill.half_streams || to.prefill.half_experts {
            self.gpu.check_half_buffers()?;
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
        p.experts_beside = to.prefill.experts_beside;
        p.small_experts = to.prefill.small_experts;
        p.small_experts_rows = to.prefill.small_experts_rows;
        p.expert_space = to.prefill.expert_space;
        p.expert_lean = to.prefill.expert_lean;
        p.expert_blocks = to.prefill.expert_blocks;
        p.even_rows = to.prefill.even_rows;
        p.half_gdp = to.prefill.half_gdp;
        p.half_streams = to.prefill.half_streams;
        p.half_experts = to.prefill.half_experts;
        p.direct_kv = to.prefill.direct_kv;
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
        if copies && self.opts.prompt_original {
            self.reorder_originals()?;
            return Ok(false);
        }
        Ok(copies)
    }

    /// Writes the copies of the original weights whose order changed again, into the same buffers.
    /// If that fails there are no copies, and prompts are refused from then on.
    fn reorder_originals(&mut self) -> Result<()> {
        let gone = || Error::Plan("the original weights for prompts are gone".into());
        let (dir, mut load) = self.prompt_source.clone().ok_or_else(gone)?;
        let copies = self.resident.take().ok_or_else(gone)?;
        load.prompt_copies = Some(self.opts.prefill.pdense_blocks);
        if load.threads == 0 {
            load.threads = std::thread::available_parallelism().map_or(4, |n| n.get());
        }
        let (gpu, arena) = (&mut self.gpu, &mut self.model.arena);
        // Without a device that computes, the checkpoint may be headers alone.
        let done = if crate::null_driver::enabled() {
            Ok(())
        } else {
            DeviceModel::each_prompt_copy(&dir, &load, true, &mut |(at, name), _, _, copy, _| {
                let same = arena.plan().placement(at)?.name == name;
                let to = copies.get(at).filter(|_| same).ok_or_else(gone)?;
                arena.upload_buffer(gpu, to, &crate::prompt_weights::bytes(copy), load.upload)?;
                Ok(())
            })
        };
        if let Err(e) = done {
            copies.free(gpu);
            return Err(e);
        }
        self.resident = Some(copies);
        Ok(())
    }

    /// Drops what is recorded for prompts, and with `copies` the FP16 copies of the weights. The
    /// next prompt makes them again. Copies of the original weights stay: they are not made from
    /// what is on the device.
    pub fn drop_prompt_path(&mut self, copies: bool) {
        if let Some(p) = self.prefill.take() {
            p.free(&mut self.gpu);
        }
        if copies
            && !self.opts.prompt_original
            && let Some(r) = self.resident.take()
        {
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

    /// In a walk: the commands of the chunks read since the last call, as text. The first call
    /// begins it.
    pub fn chunk_commands(&mut self) -> Vec<String> {
        self.gpu.note_chunk_commands()
    }

    /// Words of one GDP state in the pool, for reading [`VkBackend::chunk_commands`].
    pub fn state_words(&self) -> u32 {
        self.pool.slot_words()
    }

    /// Forgets in which rounds of a walk the kernels ran.
    pub fn forget_walk_rounds(&mut self) {
        self.gpu.forget_walk_rounds();
    }
}
