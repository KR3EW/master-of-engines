//! Kernels of the write path that a kernel tuning chooses by name (its
//! `fast` section): each keeps the bits of the kernel it replaces.
//!
//! * `router: group` — the router with the rows side by side and the
//!   grouping of the chosen experts done by all lanes
//!   ([`crate::variant7::attn::router_group`]);
//! * `attn_chunk: kloop` — the attention kernel with the key of a record
//!   read once per lane instead of once per head ([`attn::chunk_kloop`]);
//! * `attn_gather: wide<n>` — the copy of the selected records with the
//!   lanes of a workgroup across one record, `n` records per workgroup
//!   ([`attn::gather_wide`]).
//!
//! What a choice needs from the device is data ([`FastChoice::requires`]);
//! a kernel the device cannot take keeps its standard form.

use crate::error::{Error, Result};
use crate::requires::{Requires, ops};
use std::collections::BTreeMap;

#[path = "variant8_attn.rs"]
pub mod attn;
#[path = "variant8_trunk.rs"]
pub mod trunk;

/// Records per workgroup the wide gather can be asked for.
pub const GATHER_GROUPS: [u32; 5] = [64, 32, 16, 8, 4];

/// The kernels chosen by name; the default is the standard kernel of each.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct FastChoice {
    /// Independent stages of a two-row pass side by side.
    pub decode_order: crate::decode_order::DecodeOrder,
    /// Passes of this many rows and more start the routed experts beside the input projections of
    /// the recurrent mixer ([`crate::decode_order::DecodeOrder::early`]); 0: none.
    pub expert_early: u32,
    /// Issue the independent shortcut and GDP products together.
    pub gdp_joined: bool,
    /// ... at eight rows too.
    pub gdp_joined_wide: bool,
    /// ... in tiles that keep the activations ([`crate::variant3::mixer_input`]).
    pub gdp_tile: bool,
    /// ... at two and three rows too.
    pub gdp_tile_any: bool,
    /// ... by waves of 32 lanes, at every row count they serve.
    pub gdp_waves32: bool,
    /// Register-resident state for the small row stages.
    pub gdp_quad: bool,
    /// ... at eight rows too.
    pub gdp_quad_wide: bool,
    /// Use one-row draft kernels inside a requested chain.
    pub draft_one: bool,
    /// How several conversations draft.
    pub draft_group: crate::head::DraftGroup,
    /// Drafts of requests with a nucleus filter are drawn without it, on the device. The pass
    /// that verifies them keeps the filter, so no token depends on it. No kernel of its own.
    pub draft_free: bool,
    /// Packed proposal panel size for a one-row draft chain. Zero keeps the exact list.
    pub draft_panel: u32,
    /// Router with the grouping by all lanes.
    pub router_group: bool,
    /// No copy of the sublayer outputs outside traces.
    pub no_update: bool,
    /// No barrier between a router and the mixer behind it ([`crate::router_free`]).
    pub router_free: bool,
    /// After a pass the host reads its results from a cached buffer and leaves the
    /// kernels' own counters alone.
    pub host_lean: bool,
    /// The page tables of the next step are made while the device computes this one
    /// ([`crate::attn::early`]). No kernel depends on it.
    pub tables_ahead: bool,
    /// ... and the draft goes behind the pass in one submission ([`crate::backend`]).
    pub draft_ahead: bool,
    /// Attention kernel with the key read once per lane.
    pub attn_kloop: bool,
    /// Records per workgroup of the wide gather (`0`: the standard gather).
    pub attn_gather: u32,
    /// Address map, with a four-row kernel for small stages where supported.
    pub dattn_direct: bool,
    /// Use four-page indexer blocks.
    pub dattn_block: bool,
    /// Use the four-output input-projection tile.
    pub dattn_tile: bool,
    /// ... as wave tiles at two and more rows.
    pub dattn_tile_wave: bool,
    /// The three choices above at eight rows too.
    pub dattn_wide: bool,
    /// Whole logit rows of four and eight rows with kept activations.
    pub head_keep: bool,
    /// The draft step with its two chains side by side ([`crate::decode_order::draft`]).
    pub draft_chains: bool,
    /// The product of the routed sum beside the first product of the shared
    /// expert ([`crate::moe_block::MoeSublayer::post_stages`]).
    pub up_first: bool,
    /// The wave tiles at eight rows by waves whose lanes share a block in fours
    /// ([`crate::trunkgen::quad_tile`]): matrix rows per wave, 0 for none.
    pub eight_quad: u32,
    /// Some wave tiles of passes of three rows load the codes of all their matrix rows at once
    /// ([`crate::trunkgen::wave_tile`]). Not with `mul_add`: its kernels do so already.
    pub wave_load: bool,
    /// The draft context of a pass by kernels for the rows of that pass
    /// ([`crate::mtp::MtpOp::context_stages`]).
    pub context_rows: bool,
    /// One rounding per weight in the products of the write path ([`crate::fuse`]): other bits,
    /// the same at every row count.
    pub mul_add: bool,
    /// The weights are loaded past the caches ([`crate::weight_loads`]).
    pub weight_stream: bool,
    /// The scans of the head read their logits through shared memory.
    pub head_copy: bool,
    /// The screened head draws with `top_k` and `top_p` too ([`crate::head::HeadSpec::rank`]).
    pub head_rank: bool,
    /// Long contexts go through a coarse copy of the indexer keys first ([`crate::attn::sieve`]).
    pub index_sieve: bool,
    /// The selection after the index scores and the addresses of the records in one kernel, for
    /// contexts it can look through ([`crate::indexer::one`]).
    pub select_one: bool,
    /// The four-head attention kernel broadcasts queries and weights.
    pub attn_cast: bool,
    /// The four-head attention kernel reads four records at a time.
    pub attn_together: bool,
    /// Four heads per workgroup quarter at more than two rows.
    pub dattn_wide_quad: bool,
}

/// The names a tuning may give per key.
pub fn catalogue() -> Vec<(&'static str, Vec<String>)> {
    let mut gather = vec!["std".to_string()];
    gather.extend(GATHER_GROUPS.iter().map(|g| format!("wide{g}")));
    vec![
        (
            "decode_order",
            crate::decode_order::DecodeOrder::NAMES
                .map(str::to_string)
                .to_vec(),
        ),
        (
            "expert_start",
            vec!["std".into(), "early".into(), "all".into()],
        ),
        (
            "gdp_input",
            vec![
                "std".into(),
                "joined".into(),
                "joined-wide".into(),
                "tile".into(),
                "tile-any".into(),
            ],
        ),
        ("gdp_waves", vec!["std".into(), "w32".into()]),
        (
            "gdp_state",
            vec!["std".into(), "quad".into(), "quad-wide".into()],
        ),
        (
            "draft_panel",
            std::iter::once("std".to_string())
                .chain(crate::head::PANEL_SIZES.map(|n| n.to_string()))
                .collect(),
        ),
        ("draft_rows", vec!["std".into(), "one".into()]),
        (
            "draft_group",
            vec!["std".into(), "kept".into(), "together".into()],
        ),
        ("draft_filter", vec!["std".into(), "free".into()]),
        ("router", vec!["std".into(), "group".into()]),
        ("router_next", vec!["std".into(), "free".into()]),
        ("host_read", vec!["std".into(), "lean".into()]),
        ("ahead", vec!["std".into(), "tables".into(), "draft".into()]),
        ("update_copy", vec!["std".into(), "none".into()]),
        ("attn_chunk", vec!["std".into(), "kloop".into()]),
        ("attn_gather", gather),
        ("dattn_direct", vec!["std".into(), "auto".into()]),
        ("dattn_block", vec!["std".into(), "block".into()]),
        (
            "dattn_tile",
            vec!["std".into(), "tile".into(), "wave".into()],
        ),
        ("head_rows", vec!["std".into(), "keep".into()]),
        ("draft_order", vec!["std".into(), "chains".into()]),
        ("moe_up", vec!["std".into(), "first".into()]),
        (
            "eight_rows",
            vec!["std".into(), "quad4".into(), "quad8".into()],
        ),
        ("wave_load", vec!["std".into(), "ahead".into()]),
        ("mtp_context", vec!["std".into(), "rows".into()]),
        ("mul_add", vec!["std".into(), "fma".into()]),
        ("weight_loads", vec!["std".into(), "stream".into()]),
        ("head_scan", vec!["std".into(), "copy".into()]),
        ("head_rank", vec!["std".into(), "free".into()]),
        ("index_sieve", vec!["std".into(), "coarse".into()]),
        ("index_select", vec!["std".into(), "one".into()]),
        ("attn_uniform", vec!["std".into(), "cast".into()]),
        ("attn_fetch", vec!["std".into(), "together".into()]),
        (
            "dattn_wide",
            vec!["std".into(), "rows".into(), "quad".into()],
        ),
    ]
}

impl FastChoice {
    /// Reads the choice from the names of a tuning (`key -> name`); unknown
    /// keys and names are errors.
    pub fn from_names(names: &BTreeMap<String, String>) -> Result<FastChoice> {
        let mut c = FastChoice::default();
        let cat = catalogue();
        for (k, v) in names {
            let Some((_, allowed)) = cat.iter().find(|(key, _)| key == k) else {
                return Err(Error::Plan(format!(
                    "kernel tuning: unknown fast kernel `{k}`"
                )));
            };
            if !allowed.contains(v) {
                return Err(Error::Plan(format!(
                    "kernel tuning: fast kernel `{k}` has no variant `{v}` (one of {})",
                    allowed.join(", ")
                )));
            }
            match (k.as_str(), v.as_str()) {
                ("dattn_direct", n) => c.dattn_direct = n == "auto",
                ("dattn_block", n) => c.dattn_block = n == "block",
                ("dattn_tile", n) => {
                    c.dattn_tile = n != "std";
                    c.dattn_tile_wave = n == "wave";
                }
                ("head_rows", n) => c.head_keep = n == "keep",
                ("expert_start", n) => {
                    c.expert_early = match n {
                        "early" => 5,
                        "all" => 2,
                        _ => 0,
                    }
                }
                ("draft_order", n) => c.draft_chains = n == "chains",
                ("moe_up", n) => c.up_first = n == "first",
                ("eight_rows", n) => {
                    c.eight_quad = match n {
                        "quad4" => 4,
                        "quad8" => 8,
                        _ => 0,
                    }
                }
                ("wave_load", n) => c.wave_load = n == "ahead",
                ("mtp_context", n) => c.context_rows = n == "rows",
                ("mul_add", n) => c.mul_add = n == "fma",
                ("weight_loads", n) => c.weight_stream = n == "stream",
                ("head_scan", n) => c.head_copy = n == "copy",
                ("head_rank", n) => c.head_rank = n == "free",
                ("index_sieve", n) => c.index_sieve = n == "coarse",
                ("index_select", n) => c.select_one = n == "one",
                ("attn_uniform", n) => c.attn_cast = n == "cast",
                ("attn_fetch", n) => c.attn_together = n == "together",
                ("dattn_wide", n) => {
                    c.dattn_wide = n != "std";
                    c.dattn_wide_quad = n == "quad";
                }
                ("decode_order", n) => {
                    c.decode_order = crate::decode_order::DecodeOrder::from_name(n);
                }
                ("gdp_input", n) => {
                    c.gdp_joined = n != "std";
                    c.gdp_joined_wide = n != "std" && n != "joined";
                    c.gdp_tile_any = n == "tile-any";
                    c.gdp_tile = n == "tile" || c.gdp_tile_any;
                }
                ("gdp_waves", n) => c.gdp_waves32 = n == "w32",
                ("gdp_state", n) => {
                    c.gdp_quad = n != "std";
                    c.gdp_quad_wide = n == "quad-wide";
                }
                ("draft_panel", n) if n != "std" => {
                    c.draft_panel = n
                        .parse()
                        .map_err(|_| Error::Plan("draft panel size".into()))?
                }
                ("draft_rows", n) => c.draft_one = n == "one",
                ("draft_group", n) => {
                    c.draft_group = match n {
                        "kept" => crate::head::DraftGroup::Kept,
                        "together" => crate::head::DraftGroup::Together,
                        _ => crate::head::DraftGroup::Apart,
                    }
                }
                ("draft_filter", n) => c.draft_free = n == "free",
                ("router", n) => c.router_group = n == "group",
                ("router_next", n) => c.router_free = n == "free",
                ("host_read", n) => c.host_lean = n == "lean",
                ("ahead", n) => {
                    c.tables_ahead = n != "std";
                    c.draft_ahead = n == "draft";
                }
                ("update_copy", n) => c.no_update = n == "none",
                ("attn_chunk", n) => c.attn_kloop = n == "kloop",
                ("attn_gather", "std") => c.attn_gather = 0,
                ("attn_gather", n) => {
                    c.attn_gather = n.trim_start_matches("wide").parse().unwrap_or(0);
                }
                _ => {}
            }
        }
        if c.draft_panel != 0 && !c.draft_one {
            return Err(Error::Plan("draft_panel requires draft_rows=one".into()));
        }
        if c.draft_group != crate::head::DraftGroup::Apart && !c.draft_one {
            return Err(Error::Plan("draft_group requires draft_rows=one".into()));
        }
        if c.gdp_waves32 && !c.gdp_tile {
            return Err(Error::Plan(
                "gdp_waves requires gdp_input=tile or tile-any".into(),
            ));
        }
        if c.expert_early != 0 && !c.decode_order.wide {
            return Err(Error::Plan(
                "expert_start requires decode_order=wide".into(),
            ));
        }
        Ok(c)
    }

    /// The names of this choice (only what differs from the standard).
    pub fn names(&self) -> BTreeMap<String, String> {
        let mut m = BTreeMap::new();
        for (on, k, v) in [
            (self.dattn_direct, "dattn_direct", "auto"),
            (self.dattn_block, "dattn_block", "block"),
            (self.dattn_tile, "dattn_tile", "tile"),
            (self.dattn_tile_wave, "dattn_tile", "wave"),
            (self.head_keep, "head_rows", "keep"),
            (self.draft_chains, "draft_order", "chains"),
            (self.draft_free, "draft_filter", "free"),
            (self.up_first, "moe_up", "first"),
            (self.expert_early == 5, "expert_start", "early"),
            (self.expert_early == 2, "expert_start", "all"),
            (self.eight_quad == 4, "eight_rows", "quad4"),
            (self.eight_quad == 8, "eight_rows", "quad8"),
            (self.gdp_waves32, "gdp_waves", "w32"),
            (self.context_rows, "mtp_context", "rows"),
            (self.wave_load, "wave_load", "ahead"),
            (self.mul_add, "mul_add", "fma"),
            (self.weight_stream, "weight_loads", "stream"),
            (self.head_copy, "head_scan", "copy"),
            (self.head_rank, "head_rank", "free"),
            (self.index_sieve, "index_sieve", "coarse"),
            (self.select_one, "index_select", "one"),
            (self.attn_cast, "attn_uniform", "cast"),
            (self.attn_together, "attn_fetch", "together"),
            (self.router_free, "router_next", "free"),
            (self.host_lean, "host_read", "lean"),
            (self.tables_ahead, "ahead", "tables"),
            (self.draft_ahead, "ahead", "draft"),
            (self.no_update, "update_copy", "none"),
        ] {
            if on {
                m.insert(k.into(), v.into());
            }
        }
        if self.dattn_wide {
            let n = if self.dattn_wide_quad { "quad" } else { "rows" };
            m.insert("dattn_wide".into(), n.into());
        }
        if self.decode_order.any() {
            let n = if self.decode_order.wide {
                "wide"
            } else {
                "chains"
            };
            m.insert("decode_order".into(), n.into());
        }
        if self.gdp_joined {
            let n = if self.gdp_tile_any {
                "tile-any"
            } else if self.gdp_tile {
                "tile"
            } else if self.gdp_joined_wide {
                "joined-wide"
            } else {
                "joined"
            };
            m.insert("gdp_input".into(), n.into());
        }
        if self.gdp_quad {
            let n = if self.gdp_quad_wide {
                "quad-wide"
            } else {
                "quad"
            };
            m.insert("gdp_state".into(), n.into());
        }
        if self.draft_panel != 0 {
            m.insert("draft_panel".into(), self.draft_panel.to_string());
        }
        if self.draft_one {
            m.insert("draft_rows".into(), "one".into());
        }
        match self.draft_group {
            crate::head::DraftGroup::Apart => {}
            crate::head::DraftGroup::Kept => {
                m.insert("draft_group".into(), "kept".into());
            }
            crate::head::DraftGroup::Together => {
                m.insert("draft_group".into(), "together".into());
            }
        }
        if self.router_group {
            m.insert("router".to_string(), "group".to_string());
        }
        if self.attn_kloop {
            m.insert("attn_chunk".to_string(), "kloop".to_string());
        }
        if self.attn_gather != 0 {
            m.insert(
                "attn_gather".to_string(),
                format!("wide{}", self.attn_gather),
            );
        }
        m
    }

    /// What the chosen kernels need from the device, one entry per kernel.
    /// The attention kernels use no subgroup operation and no workgroup
    /// memory beyond the standard kernel's.
    pub fn requires(&self) -> Vec<(String, Requires)> {
        let mut out = Vec::new();
        if self.head_keep {
            out.push(("wide head `keep`".into(), crate::head::keep::NEEDS));
        }
        if self.gdp_joined {
            out.push((
                "fast GDP input `joined`".into(),
                crate::variant3::joined_input::NEEDS,
            ));
        }
        if self.gdp_quad {
            out.push((
                "fast GDP state `quad`".into(),
                crate::variant3::quad_state::NEEDS,
            ));
        }
        if self.router_group {
            out.push(("fast router `group`".to_string(), ROUTER_GROUP_REQUIRES));
        }
        out
    }
}

/// What the grouping router needs: shuffles that test `gl_SubgroupSize`, the
/// scores of all rows in workgroup memory.
pub const ROUTER_GROUP_REQUIRES: Requires = Requires {
    min_subgroup: 0,
    subgroup_ops: ops::BASIC | ops::SHUFFLE,
    shared_bytes: 20 << 10,
};

/// Lanes of the grouping router's workgroup; a device with a smaller limit
/// keeps the standard router.
pub const ROUTER_GROUP_LANES: u32 = 64 * crate::trunk::MAX_STAGE;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn joined_input_is_opt_in() {
        let m = BTreeMap::from([("gdp_input".to_string(), "joined".to_string())]);
        let c = FastChoice::from_names(&m).unwrap();
        assert_eq!(c.names(), m);
        assert_eq!(c.requires().len(), 1);
    }

    #[test]
    fn waves_of_32_need_the_tile() {
        let mut m = BTreeMap::from([("gdp_waves".to_string(), "w32".to_string())]);
        assert!(FastChoice::from_names(&m).is_err());
        m.insert("gdp_input".into(), "joined-wide".into());
        assert!(FastChoice::from_names(&m).is_err());
        for tile in ["tile", "tile-any"] {
            m.insert("gdp_input".into(), tile.into());
            let c = FastChoice::from_names(&m).unwrap();
            assert!(c.gdp_waves32);
            assert_eq!(c.names(), m);
        }
    }

    #[test]
    fn experts_start_early_from_a_number_of_rows_on() {
        assert_eq!(FastChoice::default().expert_early, 0);
        for (name, rows) in [("early", 5), ("all", 2)] {
            let mut m = BTreeMap::from([("expert_start".to_string(), name.to_string())]);
            // The usual order and the one of two rows only know no such block.
            assert!(FastChoice::from_names(&m).is_err());
            m.insert("decode_order".into(), "chains".into());
            assert!(FastChoice::from_names(&m).is_err());
            m.insert("decode_order".into(), "wide".into());
            let c = FastChoice::from_names(&m).unwrap();
            assert_eq!(c.expert_early, rows);
            assert_eq!(c.names(), m);
        }
    }

    #[test]
    fn register_state_is_opt_in() {
        let m = BTreeMap::from([("gdp_state".to_string(), "quad".to_string())]);
        let c = FastChoice::from_names(&m).unwrap();
        assert_eq!(c.names(), m);
        assert_eq!(c.requires().len(), 1);
        assert!(FastChoice::default().names().is_empty());
    }

    #[test]
    fn names_round_trip_and_unknown_names_are_refused() {
        let mut m = BTreeMap::new();
        m.insert("router".to_string(), "group".to_string());
        m.insert("attn_chunk".to_string(), "kloop".to_string());
        m.insert("attn_gather".to_string(), "wide8".to_string());
        let c = FastChoice::from_names(&m).unwrap();
        assert_eq!(
            c,
            FastChoice {
                gdp_joined: false,
                gdp_joined_wide: false,
                gdp_tile: false,
                gdp_tile_any: false,
                gdp_quad_wide: false,
                gdp_quad: false,
                router_group: true,
                attn_kloop: true,
                attn_gather: 8,
                ..Default::default()
            }
        );
        assert_eq!(c.names(), m);
        for (k, v) in [
            ("dattn_direct", "auto"),
            ("dattn_block", "block"),
            ("dattn_tile", "tile"),
            ("router_next", "free"),
            ("host_read", "lean"),
            ("update_copy", "none"),
            ("draft_rows", "one"),
            ("draft_panel", "32768"),
            ("wave_load", "ahead"),
            ("draft_group", "together"),
            ("draft_filter", "free"),
            ("weight_loads", "stream"),
        ] {
            m.insert(k.into(), v.into());
        }
        assert_eq!(FastChoice::from_names(&m).unwrap().names(), m);
        assert_eq!(
            FastChoice::from_names(&BTreeMap::new()).unwrap(),
            FastChoice::default()
        );
        assert!(FastChoice::default().names().is_empty());
        for size in ["4096", "40960"] {
            let mut other = m.clone();
            other.insert("draft_panel".into(), size.into());
            assert!(FastChoice::from_names(&other).is_err(), "{size}");
        }
        m.insert("attn_gather".to_string(), "wide7".to_string());
        assert!(FastChoice::from_names(&m).is_err());
        let mut u = BTreeMap::new();
        u.insert("head".to_string(), "std".to_string());
        assert!(FastChoice::from_names(&u).is_err());
    }

    #[test]
    fn the_grouping_router_declares_what_its_source_needs() {
        let k =
            crate::variant7::attn::router_group(&crate::variant4::small::SmallShape::NANO).unwrap();
        let scanned = crate::requires::scan_glsl(&k.glsl);
        assert_eq!(
            scanned.subgroup_ops & !ROUTER_GROUP_REQUIRES.subgroup_ops,
            0,
            "the source uses operations the declaration does not name"
        );
        assert_eq!(scanned.min_subgroup, ROUTER_GROUP_REQUIRES.min_subgroup);
    }
}
