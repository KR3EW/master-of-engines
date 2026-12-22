//! One profile selects both paths. No implicit GPU selection or fallback.
use crate::model::{BackendArgs, BackendKind};
use moe_vk::{
    backend::VkOptions,
    prefill::f16::{attn::UnionOptions, pair::Choice},
};
use serde::Deserialize;
pub const KEYS: &str = include_str!("radeon-8060s.keys");
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub draft: usize,
    pub chain: bool,
    pub direct: bool,
    prefill: Prompt,
    write: serde_json::Value,
}
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Prompt {
    chunk: usize,
    pair: String,
    ppair: bool,
    resident: bool,
    next: bool,
    pmix: bool,
}
impl Profile {
    fn parse(text: &str) -> Result<Self, String> {
        let v: Self = serde_json::from_str(text).map_err(|e| format!("device profile: {e}"))?;
        let p = &v.prefill;
        if !(1..=3).contains(&v.draft)
            || !matches!(p.chunk, 4096 | 8192)
            || !matches!(p.pair.as_str(), "s96" | "h128x")
            || (p.next && !p.resident)
        {
            return Err("unsupported device profile".into());
        }
        // The sealed inventory covers the preset and its measured alternatives,
        // not arbitrary kernels from a user-supplied tuning document.
        let mut allowed = serde_json::from_str::<Self>(include_str!("radeon-8060s.json"))
            .map_err(|e| e.to_string())?
            .write;
        let fast = &v.write["fast"];
        for opt in ["gdp_state", "gdp_input", "draft_rows"] {
            if fast.get(opt).is_none() {
                allowed["fast"]
                    .as_object_mut()
                    .ok_or("invalid fast profile")?
                    .remove(opt);
            }
        }
        if v.write["expert"]["2"] == "t64+dg2-live-mix" {
            for rows in ["2", "4"] {
                allowed["expert"][rows] = "t64+dg2-live-mix".into();
            }
            allowed["dense_by_form"]
                .as_object_mut()
                .ok_or("invalid dense profile")?
                .retain(|key, _| !key.contains("/m"));
        }
        if v.write != allowed || v.chain != fast.get("draft_rows").is_some() {
            return Err("unplanned write settings for the sealed device profile".into());
        }
        Ok(v)
    }
    pub fn configure(&self, o: &mut VkOptions) -> Result<(), String> {
        let tuning = moe_vk::kernel_choice::KernelTuning::from_json(&self.write)
            .map_err(|e| e.to_string())?;
        o.kernels = Some(tuning);
        // Price the write path separately from prefill. Keep a full bundle
        // below the byte capacity of the generic request planner.
        o.cost.weight_bytes_per_s = 26e9;
        // A release cache may be mounted read-only. Do not mix driver-private
        // pipeline blobs with the portable verified modules.
        o.device.pipeline_cache_file = None;
        o.max_conversations = 3;
        let p = &mut o.prefill;
        p.attn_union = Some(UnionOptions::parse("4,256,p64")?);
        p.pair = Some(if self.prefill.pair == "s96" {
            Choice::S96
        } else {
            Choice::H128x
        });
        p.pdense = Some("mixed");
        p.pdense_pair = true;
        p.pstream = true;
        p.ppair = self.prefill.ppair;
        p.pdense_resident = self.prefill.resident;
        p.pdense_next = self.prefill.next;
        p.pmix = self.prefill.pmix;
        p.last_only = true;
        p.reuse_full = true;
        Ok(())
    }
}
impl BackendArgs {
    pub fn resolve_profile(&mut self) -> Result<(), String> {
        let Some(name) = &self.device_profile else {
            return Ok(());
        };
        let profile = if name == "radeon-8060s" {
            Profile::parse(include_str!("radeon-8060s.json"))?
        } else {
            Profile::parse(&std::fs::read_to_string(name).map_err(|e| format!("{name}: {e}"))?)?
        };
        if self.tier != "fast-v0"
            || self.prefill_rounding != "device-f16"
            || !matches!(self.draft_shortlist.as_str(), "auto" | "on")
            || self.backend == BackendKind::Reference
            || self.kernel_tuning != "device"
            || self.prefill_standard_experts
            || self.prefill_gdp_plan != "auto"
            || self.prefill_tflops.is_some()
            || self.prefill_gbps.is_some()
            || self.prefill_gdp_us.is_some()
            || self.prefill_profile
            || self.max_pass_rows < 8
            || !matches!(
                self.max_context,
                8192 | 16384 | 20480 | 24576 | 32768 | 49152 | 65536
            )
            || !self.budget.is_finite()
            || self.max_checkpoints < 8
            || self.gpu_timestamps.is_some()
        {
            return Err("incompatible device profile options".into());
        }
        let chunk = self.prefill_chunk.unwrap_or(if self.max_context == 8192 {
            4096
        } else {
            profile.prefill.chunk
        });
        if !matches!(chunk, 4096 | 8192) {
            return Err("profile chunk must be 4096 or 8192".into());
        }
        let p = &profile.prefill;
        let supported = match (p.pair.as_str(), chunk) {
            ("s96", 4096) => !p.ppair && !p.resident && !p.next,
            ("h128x", 4096) => !p.pmix && (!p.resident || p.ppair || p.next),
            ("h128x", 8192) => !p.pmix && p.resident && p.ppair && p.next,
            _ => false,
        };
        if !supported {
            return Err("unplanned prompt settings for the sealed device profile".into());
        }
        self.prefill_chunk = Some(chunk);
        self.max_pass_rows = self.max_pass_rows.min(32);
        self.max_checkpoints = self
            .max_checkpoints
            .min((self.max_context.div_ceil(chunk as u32) + 2).max(8));
        if self.max_context as usize <= chunk {
            return Err("the profile needs room for a full prompt chunk and writing".into());
        }
        if self.kernel_cache.is_none() {
            self.kernel_cache = std::env::current_exe()
                .ok()
                .and_then(|path| Some(path.parent()?.parent()?.join("kernel-cache")))
                .filter(|d| d.is_dir());
        }
        self.backend = BackendKind::Vulkan;
        self.max_gpu_bytes = Some(
            self.max_gpu_bytes
                .unwrap_or(74_200_000_000)
                .min(74_200_000_000),
        );
        self.budget = self.budget.min(0.2);
        self.profile = Some(profile);
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profile_is_complete() {
        let a = Profile::parse(include_str!("radeon-8060s.json")).unwrap();
        let mut o = VkOptions::default();
        a.configure(&mut o).unwrap();
        assert_eq!(a.draft, 1);
        assert!(a.chain && a.direct);
        assert_eq!(a.write["fast"]["gdp_state"], "quad");
        assert_eq!(a.write["fast"]["gdp_input"], "joined");
        assert_eq!(a.write["fast"]["draft_rows"], "one");
        assert!(
            o.prefill.pair.is_some()
                && o.prefill.pstream
                && o.prefill.reuse_full
                && o.kernels.is_some()
        );
        let mut v: serde_json::Value =
            serde_json::from_str(include_str!("radeon-8060s.json")).unwrap();
        let mut unplanned = v.clone();
        unplanned["write"]["dense"]["1"] = "tile2".into();
        assert!(Profile::parse(&unplanned.to_string()).is_err());
        v["unknown"] = true.into();
        assert!(Profile::parse(&v.to_string()).is_err());
    }
    #[derive(clap::Parser)]
    struct TestArgs {
        #[command(flatten)]
        options: BackendArgs,
    }
    fn parse(extra: &[&str]) -> Result<BackendArgs, String> {
        use clap::Parser;
        let mut options = TestArgs::try_parse_from(
            ["test", "--device-profile", "radeon-8060s"]
                .into_iter()
                .chain(extra.iter().copied()),
        )
        .map_err(|e| e.to_string())?
        .options;
        options.resolve_profile()?;
        Ok(options)
    }
    #[test]
    fn defaults_and_context_fallback() {
        let a = parse(&[]).unwrap();
        assert_eq!((a.max_context, a.prefill_chunk), (24576, Some(8192)));
        assert_eq!(
            parse(&["--max-context", "8192"]).unwrap().prefill_chunk,
            Some(4096)
        );
        assert_eq!(
            parse(&["--prefill-chunk", "4096"]).unwrap().prefill_chunk,
            Some(4096)
        );
        assert!(parse(&["--prefill-chunk", "2048"]).is_err());
    }
    #[test]
    fn incompatible_settings_are_not_silently_overridden() {
        for (k, v) in [
            ("--tier", "exact"),
            ("--prefill-rounding", "exact"),
            ("--draft-shortlist", "off"),
            ("--backend", "reference"),
            ("--max-context", "10000"),
        ] {
            assert!(parse(&[k, v]).is_err(), "{k}");
        }
    }
}
