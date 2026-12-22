//! Choice of kernel variants per kernel kind and row stage.
//!
//! Three kinds of kernels have variants ([`crate::variant`]):
//!
//! * `expert`: the routed-expert block (up-projection, down-projection,
//!   weighted sum);
//! * `dense`: the products of the trunk (dense feed-forward, the output
//!   projections, the matrices of a mixture-of-experts sublayer);
//! * `gdp`: the input projection of the GDP mixer (the product with the
//!   convolution epilogue).
//!
//! For each kind and each row stage (1, 2, 4, 8 rows) a [`KernelTuning`]
//! names one variant of the catalogues of [`crate::variant`]. Two classes
//! are kept apart:
//!
//! * variants with the order of summation of the standard kernels: drop-in
//!   replacements, bit for bit; any mix of them over the row stages gives
//!   the bits of the standard kernels;
//! * variants with a new, fixed order (a *kernel generation*, named after
//!   its parameter, with a scalar twin in `moe_twin::variant`): all row
//!   stages of a kind must then belong to the same generation, so that a row
//!   gives the same bits in every bundle.
//!
//! The variant that is not exact (8-bit inputs) cannot be chosen.
//!
//! # File format
//!
//! ```json
//! {
//!   "moe_kernel_tuning": 1,
//!   "name": "radeon-8060s",
//!   "expert": {"*": "down-unroll8"},
//!   "dense":  {"1": "std", "2": "mirror-word", "4": "tile4", "8": "tile-rowvec"},
//!   "gdp":    {"1": "std", "2": "mirror", "4": "tile-shuffle", "8": "tile-rowvec"},
//!   "generation": {"expert": "standard", "dense": "standard", "gdp": "standard"}
//! }
//! ```
//!
//! Keys of a kind are row stages or `*` (every stage not named); a missing
//! kind keeps the standard kernels. An optional object `fast` names kernels
//! of the write path that keep the bits of the kernel they replace
//! (`{"router": "group", "attn_chunk": "kloop", "attn_gather": "wide8"}`,
//! see [`crate::variant8`]). `generation` is optional: when present,
//! loading fails unless the variants form exactly these generations.

use crate::error::{Error, Result};
use crate::expert_ref::ExpertShape;
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::variant::dense::DenseVariant;
use crate::variant::expert::{Dec, Down, ExpertVariant, Up};
use moe_twin::variant::ExpertOrder;
use serde_json::{Value, json};
use std::path::Path;

/// The row stages a choice covers.
pub const STAGES: [u32; 4] = [1, 2, 4, 8];

/// Format version of the tuning file.
pub const FORMAT_VERSION: u64 = 1;

/// Name of the standard generation of every kind.
pub const STANDARD: &str = "standard";

///
/// The row stage of three rows takes the choice of the stage of four (the
/// searches measured 1, 2, 4 and 8 rows).
fn stage_index(stage: u32) -> Result<usize> {
    let stage = if stage == 3 { 4 } else { stage };
    STAGES
        .iter()
        .position(|s| *s == stage)
        .ok_or_else(|| Error::Plan(format!("no row stage {stage} (1, 2, 4 or 8)")))
}

/// Up-projection on the T64 record layout ([`crate::variant2::expert::up_t64_glsl`]):
/// one lane per row, the 64 rows of a tile read their chunk of four blocks
/// together; the order of summation of the standard kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct T64Up {
    /// Load the next chunk while the current one is computed.
    pub prefetch: bool,
    /// The inputs of the rows in shared memory, once per workgroup.
    pub inputs_in_shared: bool,
}

/// The expert kernels of one row stage: a variant of
/// [`crate::variant::expert`], or its down-projection with the T64
/// up-projection (then the records must be loaded in the T64 layout, see
/// [`crate::model::LoadOptions::expert_layout`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExpertKernel {
    /// The variant (with T64: its down-projection and order; the up part is
    /// the standard order).
    pub variant: ExpertVariant,
    /// The T64 up-projection instead of the variant's.
    pub t64: Option<T64Up>,
    /// The down-projection on the grouped layout with groups of this many
    /// columns ([`crate::variant2::expert::down_grouped_glsl`], slices of the
    /// variant) instead of the variant's.
    pub down_groups: Option<u32>,
    /// Specialize T64/DG2 by the number of rows sharing a record.
    pub live_rows: bool,
    /// Include the unpadded three-row path in the live specialization.
    pub live_three: bool,
    /// The woven pair at four and eight rows too.
    pub wide_rows: bool,
    /// Parallelize the latent mix without changing its reduction order.
    pub wide_mix: bool,
    /// Interleave the two-row shared branch with routed expert work.
    pub weave: bool,
}

impl ExpertKernel {
    /// The standard kernels.
    pub const STD: ExpertKernel = ExpertKernel {
        variant: ExpertVariant::STD,
        t64: None,
        down_groups: None,
        live_rows: false,
        live_three: false,
        wide_rows: false,
        wide_mix: false,
        weave: false,
    };

    /// The layout of the expert records the kernels read.
    pub fn layout(&self) -> moe_twin::variant2::Layout {
        use moe_twin::variant2::{DownLayout, Layout, UpLayout};
        Layout {
            up: if self.t64.is_some() {
                UpLayout::T64
            } else {
                UpLayout::Std
            },
            down: self
                .down_groups
                .map_or(DownLayout::Std, DownLayout::Grouped),
        }
    }

    /// Order of summation.
    pub fn order(&self, shape: ExpertShape) -> ExpertOrder {
        self.variant.order(shape)
    }

    /// Slices of the down-projection.
    pub fn slices(&self, shape: ExpertShape) -> u32 {
        self.variant.resolve(shape).slices(shape)
    }
}

/// Kernel variants of the trunk products at one row stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StageKernels {
    /// Products other than the GDP input projection.
    pub dense: DenseVariant,
    /// The GDP input projection.
    pub gdp: DenseVariant,
    /// The routed-expert block.
    pub expert: ExpertKernel,
}

impl StageKernels {
    /// The standard kernels.
    pub const STANDARD: StageKernels = StageKernels {
        dense: DenseVariant::Std,
        gdp: DenseVariant::Std,
        expert: ExpertKernel::STD,
    };
}

/// The variant a product of `format` with `plan` really runs: the tile
/// variants need the lane split of the wide plan (else the standard kernel,
/// which then has the same bits anyway only if the plan is the wide one: so
/// the variant is dropped), and the word decoder needs FP8 weights (else the
/// same variant with the field decoder, which has the same bits).
pub fn product_variant(v: DenseVariant, format: WeightFormat, plan: RowPlan) -> DenseVariant {
    match v {
        DenseVariant::Std => DenseVariant::Std,
        _ if plan.lanes_per_row() != 64 => DenseVariant::Std,
        // Whole waves read integer codes only.
        v if crate::trunkgen::wave_tile::is_wave(v)
            && !matches!(format.code, crate::kernelgen::Code::Int(_)) =>
        {
            DenseVariant::Std
        }
        DenseVariant::Tile {
            g,
            shuffle,
            rowvec,
            fma,
            word,
            bfe,
            w32,
        } => DenseVariant::Tile {
            g,
            shuffle,
            rowvec,
            fma,
            word: word && format == WeightFormat::FP8,
            // Floating-point codes keep the field decoder (same bits).
            bfe: bfe && matches!(format.code, crate::kernelgen::Code::Int(_)),
            w32,
        },
    }
}

/// The built-in profile of the Radeon 8060S with RADV ([`KernelTuning::radeon_8060s`]).
const RADEON_8060S: &str = include_str!("../data/radeon-8060s-radv.json");

/// The built-in G-slice-128 profile ([`KernelTuning::radeon_8060s_g128`]).
const RADEON_8060S_G128: &str = include_str!("../data/radeon-8060s-radv-g128.json");

/// The form key of a product: `<format>/c<columns>`, with `/l<lanes>` when
/// the plan has other than 64 lanes per matrix row.
pub fn form_key(format: WeightFormat, cols: u32, plan: RowPlan) -> String {
    let lanes = plan.lanes_per_row();
    if lanes == 64 {
        format!("{}/c{cols}", format.name())
    } else {
        format!("{}/c{cols}/l{lanes}", format.name())
    }
}

/// The variant of a product from the forms of a stage: the matrix
/// (`<format>/c<columns>/m<rows>`), then the form (`<format>/c<columns>`),
/// then `<format>/*`, else `fallback`.
pub fn variant_for_form(
    forms: &[(String, DenseVariant)],
    format: WeightFormat,
    cols: u32,
    rows: u32,
    plan: RowPlan,
    fallback: DenseVariant,
) -> DenseVariant {
    let key = form_key(format, cols, plan);
    let keys = [
        format!("{key}/m{rows}"),
        key,
        format!("{}/*", format.name()),
    ];
    keys.iter()
        .find_map(|k| forms.iter().find(|(f, _)| f == k))
        .map_or(fallback, |(_, v)| *v)
}

/// Expert variants that only the model uses (combinations of the
/// ingredients of the search with the slices of a generation).
fn extra_experts() -> Vec<(&'static str, ExpertVariant)> {
    let cols = |slice, unroll, word| Down::Cols {
        slice,
        unroll,
        local_size: if slice == u32::MAX { 32 } else { 96 },
        hlds: false,
        word,
    };
    let lane = |dec| Up::Lane { staged: true, dec };
    let std_up = Up::Std { group_rows: 64 };
    vec![
        (
            "down-slice128-u8",
            ExpertVariant::Split {
                up: std_up,
                down: cols(128, 8, false),
            },
        ),
        (
            "down-slice128-word",
            ExpertVariant::Split {
                up: std_up,
                down: cols(128, 1, true),
            },
        ),
        (
            "lds-word+slice128-word",
            ExpertVariant::Split {
                up: lane(Dec::Word),
                down: cols(128, 1, true),
            },
        ),
        (
            "lds-table+slice128",
            ExpertVariant::Split {
                up: lane(Dec::Table),
                down: cols(128, 1, false),
            },
        ),
        (
            "down-slice32",
            ExpertVariant::Split {
                up: std_up,
                down: cols(32, 1, false),
            },
        ),
        (
            "lds-word+slice32-word",
            ExpertVariant::Split {
                up: lane(Dec::Word),
                down: cols(32, 1, true),
            },
        ),
        (
            "down-unroll8-word",
            ExpertVariant::Split {
                up: std_up,
                down: cols(u32::MAX, 8, true),
            },
        ),
    ]
}

/// The down-projection of the second kernel search (slices of 128 columns,
/// eight columns loaded ahead, word decoder).
const DOWN_128_U8_WORD: Down = Down::Cols {
    slice: 128,
    unroll: 8,
    local_size: 96,
    hlds: false,
    word: true,
};

/// All expert kernels by name: the catalogue of the first search, the
/// combinations of their ingredients with the slices of the generations, and the T64 kernels of the second
/// search (`t64`, `t64-pf`, `t64-x`: T64 up-projection, slices of 128) with
/// `std-slice128u8` (the same down-projection after the standard
/// up-projection).
pub fn expert_catalogue() -> Vec<(&'static str, ExpertKernel)> {
    let plain = |v| ExpertKernel {
        variant: v,
        t64: None,
        down_groups: None,
        live_rows: false,
        live_three: false,
        wide_rows: false,
        wide_mix: false,
        weave: false,
    };
    let mut out: Vec<(&'static str, ExpertKernel)> = ExpertVariant::catalogue()
        .into_iter()
        .chain(extra_experts())
        .map(|(n, v)| (n, plain(v)))
        .collect();
    let down128 = ExpertVariant::Split {
        up: Up::Std { group_rows: 64 },
        down: DOWN_128_U8_WORD,
    };
    out.push(("std-slice128u8", plain(down128)));
    for (name, prefetch, inputs_in_shared) in [
        ("t64", false, false),
        ("t64-pf", true, false),
        ("t64-x", false, true),
    ] {
        out.push((
            name,
            ExpertKernel {
                variant: down128,
                t64: Some(T64Up {
                    prefetch,
                    inputs_in_shared,
                }),
                down_groups: None,
                live_rows: false,
                live_three: false,
                wide_rows: false,
                wide_mix: false,
                weave: false,
            },
        ));
    }
    for (name, dg) in [
        ("t64+dg1", 1),
        ("t64+dg2", 2),
        ("t64+dg2-live", 2),
        ("t64+dg2-live-mix", 2),
        ("t64+dg2-live-mix-r3", 2),
        ("t64+dg2-live-mix-weave", 2),
        ("t64+dg2-live-mix-weave-r3", 2),
        ("t64+dg2-live-mix-weave-wide", 2),
        ("t64+dg4", 4),
        ("t64+dg8", 8),
    ] {
        out.push((
            name,
            ExpertKernel {
                variant: down128,
                t64: Some(T64Up {
                    prefetch: false,
                    inputs_in_shared: false,
                }),
                down_groups: Some(dg),
                live_rows: name.starts_with("t64+dg2-live"),
                live_three: name.ends_with("-r3") || name.ends_with("-wide"),
                wide_rows: name.ends_with("-wide"),
                wide_mix: name.starts_with("t64+dg2-live-mix"),
                weave: name.contains("-weave"),
            },
        ));
    }
    out
}

/// The expert kernels of a name.
pub fn expert_variant(name: &str) -> Result<ExpertKernel> {
    let v = expert_catalogue()
        .into_iter()
        .find(|(n, _)| *n == name)
        .map(|(_, v)| v)
        .ok_or_else(|| Error::Plan(format!("unknown expert kernel variant `{name}`")))?;
    if matches!(v.variant, ExpertVariant::Split { up: Up::Int8, .. }) {
        return Err(Error::Plan(format!(
            "expert kernel variant `{name}` is not exact (8-bit inputs) and cannot run in the model"
        )));
    }
    Ok(v)
}

/// The dense variant of a name.
///
/// A name with the suffix `@w32` asks for the variant's pipeline with
/// subgroups of 32 lanes (tile variants without shuffles; same bits; on a
/// device without that choice the driver's subgroup size).
pub fn dense_variant(name: &str) -> Result<DenseVariant> {
    let (base, w32) = match name.strip_suffix("@w32") {
        Some(b) => (b, true),
        None => (name, false),
    };
    let v = DenseVariant::catalogue()
        .into_iter()
        .chain(DenseVariant::waves())
        .find(|(n, _)| *n == base)
        .map(|(_, v)| v)
        .ok_or_else(|| Error::Plan(format!("unknown dense kernel variant `{name}`")))?;
    if !w32 {
        return Ok(v);
    }
    match v {
        DenseVariant::Tile {
            shuffle: false,
            g,
            rowvec,
            fma,
            word,
            bfe,
            ..
        } => Ok(DenseVariant::Tile {
            g,
            shuffle: false,
            rowvec,
            fma,
            word,
            bfe,
            w32: true,
        }),
        _ => Err(Error::Plan(format!(
            "`{name}`: subgroups of 32 lanes only for tile variants without shuffles"
        ))),
    }
}

/// Name of the generation of an expert order: `standard`, or the changed
/// parameters (`G-slice-128`, `G-up8`, `G-up8-slice-64`).
pub fn expert_generation(order: ExpertOrder, hidden: u32) -> String {
    if order == ExpertOrder::standard(hidden) {
        return STANDARD.to_string();
    }
    let mut parts = vec!["G".to_string()];
    if order.up_lanes > 1 {
        parts.push(format!("up{}", order.up_lanes));
    }
    if order.down_slice < hidden {
        parts.push(format!("slice-{}", order.down_slice));
    }
    if order.up_int8 {
        parts.push("int8".into());
    }
    parts.join("-")
}

/// Name of the generation of a dense variant.
pub fn dense_generation(v: DenseVariant) -> String {
    if v.same_bits_as_standard() {
        STANDARD.to_string()
    } else {
        "G-fma".to_string()
    }
}

/// The generation of every kind of a tuning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generations {
    /// Expert block.
    pub expert: String,
    /// Trunk products.
    pub dense: String,
    /// GDP input projection.
    pub gdp: String,
}

impl Generations {
    /// Whether every kind computes in the order of the standard kernels.
    pub fn is_standard(&self) -> bool {
        self.expert == STANDARD && self.dense == STANDARD && self.gdp == STANDARD
    }

    /// The generations as JSON.
    pub fn to_json(&self) -> Value {
        json!({ "expert": self.expert, "dense": self.dense, "gdp": self.gdp })
    }

    /// Short text form: `expert G-slice-128, dense standard, gdp standard`.
    pub fn summary(&self) -> String {
        format!(
            "expert {}, dense {}, gdp {}",
            self.expert, self.dense, self.gdp
        )
    }
}

/// Variant names per kind and row stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelTuning {
    /// Where the choice comes from (`standard`, a device profile, a file).
    pub name: String,
    /// Expert block per row stage.
    pub expert: [String; 4],
    /// Trunk products per row stage.
    pub dense: [String; 4],
    /// GDP input projection per row stage.
    pub gdp: [String; 4],
    /// Products of one matrix (`<format>/c<columns>/m<rows>`), one form
    /// (`<format>/c<columns>`, with `/l<lanes>` for a plan with other than
    /// 64 lanes per row) or one format (`<format>/*`) per row stage, in that
    /// order of precedence; before `dense` and `gdp`.
    pub dense_by_form: std::collections::BTreeMap<String, [String; 4]>,
    /// Generations the source declared (checked by [`KernelTuning::check`]).
    pub declared: Option<Generations>,
    /// Kernels of the write path chosen by name, each with the bits of the
    /// kernel it replaces (`key -> name`, see [`crate::variant8`]); empty:
    /// the standard kernels.
    pub fast: std::collections::BTreeMap<String, String>,
}

fn four(name: &str) -> [String; 4] {
    std::array::from_fn(|_| name.to_string())
}

impl Default for KernelTuning {
    fn default() -> Self {
        Self::standard()
    }
}

impl KernelTuning {
    /// What the kernels of this choice need from the device, one entry per
    /// named variant and kind ([`crate::requires`]). The standard kernels
    /// need nothing beyond the engine's own checks.
    pub fn requires(&self) -> Vec<(String, crate::requires::Requires)> {
        let mut out = Vec::new();
        let mut dense = |kind: &str, names: &[String; 4]| {
            for n in names {
                if let Ok(v) = dense_variant(n) {
                    let r = v.requires();
                    if r != crate::requires::Requires::NONE {
                        out.push((format!("{kind} `{n}`"), r));
                    }
                }
            }
        };
        dense("dense", &self.dense);
        dense("gdp", &self.gdp);
        for (form, names) in &self.dense_by_form {
            dense(&format!("dense of form {form}"), names);
        }
        for n in &self.expert {
            if n != "std" {
                // The expert variants keep at most 32 KiB of staged values in
                // workgroup memory (checked per row stage by `check`).
                out.push((
                    format!("expert `{n}`"),
                    crate::requires::Requires {
                        shared_bytes: 32 << 10,
                        ..crate::requires::Requires::NONE
                    },
                ));
            }
        }
        if let Ok(f) = self.fast_choice() {
            out.extend(f.requires());
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out.dedup();
        out
    }

    /// What the device lacks for this choice, if anything.
    pub fn unmet(&self, limits: &crate::requires::Limits) -> Option<String> {
        let what: Vec<String> = self
            .requires()
            .into_iter()
            .filter_map(|(n, r)| r.unmet(limits).map(|u| format!("{n} needs {u}")))
            .collect();
        (!what.is_empty()).then(|| what.join("; "))
    }

    /// The choice for a device: `explicit` if given (an error if the device
    /// lacks what it needs), otherwise the built-in profile of the device,
    /// or the standard kernels with the reason in the name where the device
    /// lacks what the profile needs (a profile is meant for the device it
    /// names).
    pub fn resolve(
        explicit: Option<&KernelTuning>,
        device_name: &str,
        limits: &crate::requires::Limits,
    ) -> Result<KernelTuning> {
        match explicit {
            Some(t) => match t.unmet(limits) {
                None => Ok(t.clone()),
                Some(u) => Err(Error::Plan(format!(
                    "kernel tuning `{}` cannot run on this device: {u}",
                    t.name
                ))),
            },
            None => {
                let t = Self::for_device(device_name);
                Ok(match t.unmet(limits) {
                    None => t,
                    Some(u) => {
                        let mut s = Self::standard();
                        s.name =
                            format!("{STANDARD} (built-in profile `{}` not used: {u})", t.name);
                        s
                    }
                })
            }
        }
    }

    /// The standard kernels everywhere.
    pub fn standard() -> KernelTuning {
        KernelTuning {
            name: STANDARD.into(),
            expert: four("std"),
            dense: four("std"),
            gdp: four("std"),
            dense_by_form: Default::default(),
            declared: None,
            fast: Default::default(),
        }
    }

    /// The choice measured on the Radeon 8060S (RADV) by the kernel and
    /// trunk searches with the expert kernels of the standard order:
    /// products per row stage and per form, all with the bits of the
    /// standard kernels.
    pub fn radeon_8060s() -> KernelTuning {
        Self::builtin(RADEON_8060S)
    }

    /// The built-in choice on the Radeon 8060S (RADV): the expert kernel
    /// generation G-slice-128 on the T64 record layout (`t64+dg2`), products
    /// per row stage and per form with the bits of the standard kernels. The
    /// prefill path reads the same layout in the same order, so prompts read
    /// there have the bits of prompts written.
    pub fn radeon_8060s_g128() -> KernelTuning {
        Self::builtin(RADEON_8060S_G128)
    }

    fn builtin(text: &str) -> KernelTuning {
        let parsed = serde_json::from_str::<Value>(text)
            .map_err(|e| Error::Plan(e.to_string()))
            .and_then(|v| Self::from_json(&v));
        // The files are part of the crate and checked by a test; should one
        // ever not parse, the standard kernels are the safe choice.
        parsed.unwrap_or_else(|_| Self::standard())
    }

    /// The choice measured on the Radeon 8060S before the expert kernel
    /// generation: only kernels with the bits of the standard ones.
    pub fn radeon_8060s_standard_order() -> KernelTuning {
        let s = |v: [&str; 4]| v.map(str::to_string);
        KernelTuning {
            name: "profile radeon-8060s-radv standard order".into(),
            expert: four("down-unroll8"),
            dense: s(["std", "mirror-word", "tile4", "tile-rowvec"]),
            gdp: s(["std", "mirror", "tile-shuffle", "tile-rowvec"]),
            dense_by_form: Default::default(),
            declared: Some(Generations {
                expert: STANDARD.into(),
                dense: STANDARD.into(),
                gdp: STANDARD.into(),
            }),
            fast: Default::default(),
        }
    }

    /// The built-in choice for a device: the G-slice-128 profile on the
    /// Radeon 8060S with RADV, the standard kernels elsewhere.
    pub fn for_device(device_name: &str) -> KernelTuning {
        if device_name.contains("Radeon 8060S") && device_name.contains("RADV") {
            Self::radeon_8060s_g128()
        } else {
            Self::standard()
        }
    }

    /// The tuning a command line names: `device` (`None`: the built-in
    /// choice for the device), `standard`, `radeon-8060s`, or a file.
    pub fn from_arg(arg: &str) -> Result<Option<KernelTuning>> {
        match arg {
            "device" => Ok(None),
            "standard" => Ok(Some(Self::standard())),
            "radeon-8060s" => Ok(Some(Self::radeon_8060s())),
            "radeon-8060s-g128" => Ok(Some(Self::radeon_8060s_g128())),
            "radeon-8060s-standard-order" => Ok(Some(Self::radeon_8060s_standard_order())),
            file => Self::load(Path::new(file)).map(Some),
        }
    }

    /// The same variant for every stage of every kind (a quick choice for
    /// tests and cache filling).
    pub fn uniform(expert: &str, dense: &str, gdp: &str) -> KernelTuning {
        KernelTuning {
            name: format!("uniform {expert}/{dense}/{gdp}"),
            expert: four(expert),
            dense: four(dense),
            gdp: four(gdp),
            dense_by_form: Default::default(),
            declared: None,
            fast: Default::default(),
        }
    }

    /// Reads a tuning from its JSON form (see the module text).
    pub fn from_json(v: &Value) -> Result<KernelTuning> {
        let bad = |m: String| Error::Plan(format!("kernel tuning: {m}"));
        let obj = v
            .as_object()
            .ok_or_else(|| bad("not a JSON object".into()))?;
        match obj.get("moe_kernel_tuning").and_then(Value::as_u64) {
            Some(FORMAT_VERSION) => {}
            other => {
                return Err(bad(format!(
                    "`moe_kernel_tuning` must be {FORMAT_VERSION}, found {other:?}"
                )));
            }
        }
        for k in obj.keys() {
            if ![
                "moe_kernel_tuning",
                "name",
                "note",
                "expert",
                "dense",
                "gdp",
                "dense_by_form",
                "generation",
                "source",
                "fast",
            ]
            .contains(&k.as_str())
            {
                return Err(bad(format!("unknown key `{k}`")));
            }
        }
        let stages_of = |key: &str, v: Option<&Value>| -> Result<[String; 4]> {
            let mut out = four("std");
            let Some(m) = v else {
                return Ok(out);
            };
            let m = m
                .as_object()
                .ok_or_else(|| bad(format!("`{key}` must be an object")))?;
            if let Some(all) = m.get("*") {
                let name = all
                    .as_str()
                    .ok_or_else(|| bad(format!("`{key}.*` must be a string")))?;
                out = four(name);
            }
            for (stage, name) in m {
                if stage == "*" {
                    continue;
                }
                let st: u32 = stage
                    .parse()
                    .map_err(|_| bad(format!("`{key}`: `{stage}` is not a row stage")))?;
                // The file names the measured stages; three rows take the
                // choice of four.
                if !STAGES.contains(&st) {
                    return Err(bad(format!("`{key}`: no row stage {st} (1, 2, 4 or 8)")));
                }
                let i = stage_index(st).map_err(|e| bad(format!("`{key}`: {e}")))?;
                out[i] = name
                    .as_str()
                    .ok_or_else(|| bad(format!("`{key}.{stage}` must be a string")))?
                    .to_string();
            }
            Ok(out)
        };
        let kind = |key: &str| stages_of(key, obj.get(key));
        let mut dense_by_form = std::collections::BTreeMap::new();
        if let Some(f) = obj.get("dense_by_form") {
            let f = f
                .as_object()
                .ok_or_else(|| bad("`dense_by_form` must be an object".into()))?;
            for (form, v) in f {
                dense_by_form.insert(
                    form.clone(),
                    stages_of(&format!("dense_by_form.{form}"), Some(v))?,
                );
            }
        }
        let declared = match obj.get("generation") {
            None => None,
            Some(g) => {
                let field = |k: &str| -> Result<String> {
                    Ok(g.get(k)
                        .map(|v| {
                            v.as_str()
                                .map(str::to_string)
                                .ok_or_else(|| bad(format!("`generation.{k}` must be a string")))
                        })
                        .transpose()?
                        .unwrap_or_else(|| STANDARD.to_string()))
                };
                Some(Generations {
                    expert: field("expert")?,
                    dense: field("dense")?,
                    gdp: field("gdp")?,
                })
            }
        };
        let mut fast = std::collections::BTreeMap::new();
        if let Some(f) = obj.get("fast") {
            let f = f
                .as_object()
                .ok_or_else(|| bad("`fast` must be an object".into()))?;
            for (k, v) in f {
                let name = v
                    .as_str()
                    .ok_or_else(|| bad(format!("`fast.{k}` must be a string")))?;
                fast.insert(k.clone(), name.to_string());
            }
        }
        let t = KernelTuning {
            name: obj
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("file")
                .to_string(),
            expert: kind("expert")?,
            dense: kind("dense")?,
            gdp: kind("gdp")?,
            dense_by_form,
            declared,
            fast,
        };
        // Names and classes are checked now; the shape-dependent parts when
        // the model is known.
        t.check(None)?;
        Ok(t)
    }

    /// Reads a tuning file.
    pub fn load(path: &Path) -> Result<KernelTuning> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Plan(format!("kernel tuning {}: {e}", path.display())))?;
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Plan(format!("kernel tuning {}: {e}", path.display())))?;
        Self::from_json(&v).map_err(|e| {
            let msg = match e {
                Error::Plan(m) => m,
                other => other.to_string(),
            };
            Error::Plan(format!("{msg} ({})", path.display()))
        })
    }

    /// The JSON form (stages written out).
    pub fn to_json(&self) -> Value {
        let kind = |v: &[String; 4]| -> Value {
            let mut m = serde_json::Map::new();
            for (s, n) in STAGES.iter().zip(v) {
                m.insert(s.to_string(), json!(n));
            }
            Value::Object(m)
        };
        let mut out = json!({
            "moe_kernel_tuning": FORMAT_VERSION,
            "name": self.name,
            "expert": kind(&self.expert),
            "dense": kind(&self.dense),
            "gdp": kind(&self.gdp),
        });
        if !self.dense_by_form.is_empty() {
            out["dense_by_form"] = Value::Object(
                self.dense_by_form
                    .iter()
                    .map(|(f, v)| (f.clone(), kind(v)))
                    .collect(),
            );
        }
        if let Some(g) = &self.declared {
            out["generation"] = g.to_json();
        }
        if !self.fast.is_empty() {
            out["fast"] = json!(self.fast);
        }
        out
    }

    /// The kernels of the write path chosen by name ([`KernelTuning::fast`]).
    pub fn fast_choice(&self) -> Result<crate::variant8::FastChoice> {
        crate::variant8::FastChoice::from_names(&self.fast)
    }

    /// The layout of the expert records the expert kernels read.
    pub fn expert_layout(&self) -> Result<moe_twin::variant2::Layout> {
        Ok(expert_variant(&self.expert[0])?.layout())
    }

    /// The expert kernels of a row stage.
    pub fn expert_at(&self, stage: u32) -> Result<ExpertKernel> {
        expert_variant(&self.expert[stage_index(stage)?])
    }

    /// The products by form at a row stage (see
    /// [`KernelTuning::dense_by_form`]).
    pub fn forms_at(&self, stage: u32) -> Result<Vec<(String, DenseVariant)>> {
        let i = stage_index(stage)?;
        self.dense_by_form
            .iter()
            .map(|(f, v)| Ok((f.clone(), dense_variant(&v[i])?)))
            .collect()
    }

    /// The product variants of a row stage.
    pub fn stage_kernels(&self, stage: u32) -> Result<StageKernels> {
        let i = stage_index(stage)?;
        Ok(StageKernels {
            dense: dense_variant(&self.dense[i])?,
            gdp: dense_variant(&self.gdp[i])?,
            expert: expert_variant(&self.expert[i])?,
        })
    }

    /// Checks names, exactness and that every kind stays in one generation
    /// over the row stages; with the expert shape also the slices and the
    /// shared memory of every stage. Returns the generations (with an
    /// unknown shape the expert generation is named for a block of 4096
    /// hidden units, which only matters for the name of the standard
    /// order).
    pub fn check(&self, shape: Option<ExpertShape>) -> Result<Generations> {
        self.fast_choice()?;
        let hidden = shape.map_or(4096, |s| s.hidden);
        let mut eg: Option<String> = None;
        let mut layouts = std::collections::HashSet::new();
        for (i, name) in self.expert.iter().enumerate() {
            let k = expert_variant(name)?;
            layouts.insert(k.layout());
            let v = k.variant;
            let g = match shape {
                Some(sh) => {
                    v.check_stage(sh, STAGES[i])?;
                    expert_generation(v.order(sh), sh.hidden)
                }
                None => expert_generation(
                    v.order(ExpertShape {
                        latent: 768,
                        hidden,
                        top_k: 1,
                    }),
                    hidden,
                ),
            };
            match &eg {
                None => eg = Some(g),
                Some(prev) if *prev != g => {
                    return Err(Error::Plan(format!(
                        "kernel tuning `{}`: the expert kernels of the row stages belong to different generations ({prev} and {g}); a row must give the same bits in every bundle",
                        self.name
                    )));
                }
                _ => {}
            }
        }
        if layouts.len() > 1 {
            return Err(Error::Plan(format!(
                "kernel tuning `{}`: the row stages read different layouts of the expert records; the records are loaded in one layout",
                self.name
            )));
        }
        let dense_gen = |kind: &str, names: &[String; 4]| -> Result<String> {
            let mut out: Option<String> = None;
            for name in names {
                let g = dense_generation(dense_variant(name)?);
                match &out {
                    None => out = Some(g),
                    Some(prev) if *prev != g => {
                        return Err(Error::Plan(format!(
                            "kernel tuning `{}`: the {kind} kernels of the row stages belong to different generations ({prev} and {g})",
                            self.name
                        )));
                    }
                    _ => {}
                }
            }
            Ok(out.unwrap_or_else(|| STANDARD.to_string()))
        };
        for (form, names) in &self.dense_by_form {
            if dense_gen(form, names)? != STANDARD {
                return Err(Error::Plan(format!(
                    "kernel tuning `{}`: the kernels of form {form} are not in the standard order",
                    self.name
                )));
            }
        }
        let gens = Generations {
            expert: eg.unwrap_or_else(|| STANDARD.to_string()),
            dense: dense_gen("dense", &self.dense)?,
            gdp: dense_gen("gdp", &self.gdp)?,
        };
        if let Some(d) = &self.declared {
            // Slices as wide as the experts or wider are one slice: on such a
            // model (a test model with narrow experts) the kernels of a slice
            // generation compute in the standard order, and a profile that
            // declares the generation is still right.
            let one_slice = shape.is_some_and(|sh| {
                d.expert
                    .strip_prefix("G-slice-")
                    .and_then(|n| n.parse::<u32>().ok())
                    .is_some_and(|n| sh.hidden <= n)
            });
            let expected = Generations {
                expert: if one_slice {
                    STANDARD.to_string()
                } else {
                    d.expert.clone()
                },
                ..d.clone()
            };
            if expected != gens {
                return Err(Error::Plan(format!(
                    "kernel tuning `{}` declares the generations ({}) but its variants form ({})",
                    self.name,
                    d.summary(),
                    gens.summary()
                )));
            }
        }
        Ok(gens)
    }

    /// What the tuning chose, for reports: name, variants per kind and
    /// stage, generations.
    pub fn report(&self, shape: Option<ExpertShape>) -> Value {
        let mut v = self.to_json();
        if let Some(o) = v.as_object_mut() {
            o.remove("moe_kernel_tuning");
            o.remove("generation");
        }
        v["generation"] = match self.check(shape) {
            Ok(g) => g.to_json(),
            Err(e) => json!({ "error": e.to_string() }),
        };
        v["expert_record_layout"] = json!(match self.expert_layout() {
            Ok(l) => l.name(),
            Err(_) => "unknown".into(),
        });
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: ExpertShape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };

    #[test]
    fn the_profiles_and_the_standard_are_in_the_standard_generation() {
        for t in [
            KernelTuning::standard(),
            KernelTuning::radeon_8060s_standard_order(),
            KernelTuning::for_device("Apple M5"),
        ] {
            assert!(t.check(Some(SHAPE)).unwrap().is_standard(), "{}", t.name);
        }
        assert_eq!(
            KernelTuning::for_device("Apple M5"),
            KernelTuning::standard()
        );
        assert_eq!(
            KernelTuning::for_device("AMD Radeon 8060S Graphics (RADV STRIX_HALO)"),
            KernelTuning::radeon_8060s_g128()
        );
    }

    /// The built-in profile of a device must load every model there, also a
    /// test model whose experts are narrower than the slices it declares.
    #[test]
    fn a_slice_profile_fits_a_model_with_narrow_experts() {
        let profile = KernelTuning::radeon_8060s_g128();
        assert_eq!(profile.check(Some(SHAPE)).unwrap().expert, "G-slice-128");
        for hidden in [64, 128] {
            let narrow = ExpertShape {
                latent: 32,
                hidden,
                top_k: 10,
            };
            let g = profile.check(Some(narrow)).unwrap();
            assert_eq!(g.expert, STANDARD, "hidden {hidden}");
        }
        // A declaration the variants do not form on a wide model stays an error.
        let wrong = KernelTuning {
            declared: profile.declared.clone(),
            ..KernelTuning::standard()
        };
        assert!(wrong.check(Some(SHAPE)).is_err());
    }

    #[test]
    fn choices_the_device_cannot_honour_are_refused_or_fall_back() {
        use crate::requires::Limits;
        let narrow = Limits::with_subgroup(8);
        let wide = Limits::with_subgroup(64);
        let s = |v: [&str; 4]| v.map(str::to_string);
        let shuffle = KernelTuning {
            name: "shuffle".into(),
            gdp: s(["std", "mirror", "tile-shuffle", "tile-rowvec"]),
            ..KernelTuning::standard()
        };
        // Asked for: an error on the narrow device, the choice on the wide one.
        let e = KernelTuning::resolve(Some(&shuffle), "llvmpipe", &narrow).unwrap_err();
        assert!(e.to_string().contains("at least 32 lanes"), "{e}");
        assert_eq!(
            KernelTuning::resolve(Some(&shuffle), "llvmpipe", &wide).unwrap(),
            shuffle
        );
        // Every variant of the catalogue with a need is refused where it is
        // not met and accepted where it is.
        for (name, v) in DenseVariant::catalogue() {
            let t = KernelTuning {
                name: name.into(),
                dense: s([name; 4]),
                ..KernelTuning::standard()
            };
            let r = v.requires();
            assert_eq!(
                KernelTuning::resolve(Some(&t), "x", &narrow).is_err(),
                r.unmet(&narrow).is_some(),
                "{name}"
            );
            assert!(
                KernelTuning::resolve(Some(&t), "x", &wide).is_ok(),
                "{name}"
            );
        }
        // A built-in profile falls back to the standard kernels, saying why.
        let radeon = "AMD Radeon 8060S Graphics (RADV STRIX_HALO)";
        let profile = KernelTuning::for_device(radeon);
        if profile.unmet(&narrow).is_some() {
            let t = KernelTuning::resolve(None, radeon, &narrow).unwrap();
            assert!(t.name.starts_with(STANDARD), "{}", t.name);
            assert!(t.name.contains("not used"), "{}", t.name);
            assert_eq!(t.dense, KernelTuning::standard().dense);
        }
        assert_eq!(KernelTuning::resolve(None, radeon, &wide).unwrap(), profile);
        // A device with little workgroup memory: no expert variant.
        let small = Limits {
            shared_bytes: 16 << 10,
            ..wide
        };
        assert!(
            KernelTuning::resolve(Some(&KernelTuning::radeon_8060s_g128()), radeon, &small)
                .is_err()
        );
    }

    #[test]
    fn the_json_form_round_trips_and_stars_fill_the_stages() {
        let t = KernelTuning::radeon_8060s();
        let back = KernelTuning::from_json(&t.to_json()).unwrap();
        assert_eq!(back, t);
        let v = json!({"moe_kernel_tuning": 1, "expert": {"*": "down-slice128", "8": "down-slice128-u8"},
                       "generation": {"expert": "G-slice-128"}});
        let t = KernelTuning::from_json(&v).unwrap();
        assert_eq!(t.expert[0], "down-slice128");
        assert_eq!(t.expert[3], "down-slice128-u8");
        assert_eq!(t.dense, four("std"));
        assert_eq!(t.check(Some(SHAPE)).unwrap().expert, "G-slice-128");
    }

    #[test]
    fn mixed_generations_unknown_names_and_inexact_variants_are_refused() {
        let mixed = json!({"moe_kernel_tuning": 1, "expert": {"*": "std", "8": "down-slice128"}});
        assert!(KernelTuning::from_json(&mixed).is_err());
        let fma = json!({"moe_kernel_tuning": 1, "dense": {"*": "tile", "4": "tile-fma"}});
        assert!(KernelTuning::from_json(&fma).is_err());
        let unknown = json!({"moe_kernel_tuning": 1, "dense": {"1": "tile9"}});
        assert!(KernelTuning::from_json(&unknown).is_err());
        let int8 = json!({"moe_kernel_tuning": 1, "expert": {"*": "up-int8dot"}});
        assert!(KernelTuning::from_json(&int8).is_err());
        let stage = json!({"moe_kernel_tuning": 1, "expert": {"3": "std"}});
        assert!(KernelTuning::from_json(&stage).is_err());
        let version = json!({"moe_kernel_tuning": 2});
        assert!(KernelTuning::from_json(&version).is_err());
        let declared = json!({"moe_kernel_tuning": 1, "expert": {"*": "down-unroll8"},
                              "generation": {"expert": "G-slice-128"}});
        assert!(KernelTuning::from_json(&declared).is_err());
        let layouts = json!({"moe_kernel_tuning": 1, "expert": {"*": "t64", "8": "down-slice128"}});
        assert!(KernelTuning::from_json(&layouts).is_err());
        let groups = json!({"moe_kernel_tuning": 1, "expert": {"*": "t64+dg2", "8": "t64+dg1"}});
        assert!(KernelTuning::from_json(&groups).is_err());
        let t64 = json!({"moe_kernel_tuning": 1, "expert": {"*": "t64", "1": "t64-x"}});
        assert_eq!(
            KernelTuning::from_json(&t64)
                .unwrap()
                .expert_layout()
                .unwrap()
                .name(),
            "t64-dstd"
        );
    }

    #[test]
    fn generations_are_named_after_their_parameters() {
        let g = |name: &str| expert_generation(expert_variant(name).unwrap().order(SHAPE), 4096);
        assert_eq!(g("std"), "standard");
        assert_eq!(g("down-unroll8"), "standard");
        assert_eq!(g("up-lds-word"), "standard");
        assert_eq!(g("down-slice128"), "G-slice-128");
        assert_eq!(g("lds-word+slice128-word"), "G-slice-128");
        assert_eq!(g("down-slice128-u8"), "G-slice-128");
        assert_eq!(g("fused64"), "G-slice-64");
        assert_eq!(g("up-split8"), "G-up8");
        assert_eq!(g("t64"), "G-slice-128");
        assert_eq!(g("t64-x"), "G-slice-128");
        assert_eq!(g("std-slice128u8"), "G-slice-128");
        assert_eq!(g("t64+dg2"), "G-slice-128");
        assert_eq!(
            dense_generation(dense_variant("tile-fma").unwrap()),
            "G-fma"
        );
        assert_eq!(
            dense_generation(dense_variant("tile-rowvec").unwrap()),
            "standard"
        );
    }

    #[test]
    fn the_built_in_profiles_parse_and_keep_the_prefill_path_by_default() {
        let t = KernelTuning::radeon_8060s();
        assert_eq!(t.name, "profile radeon-8060s-radv");
        assert!(t.check(None).unwrap().is_standard());
        assert_eq!(t.expert_layout().unwrap(), moe_twin::variant2::Layout::STD);
        assert!(!t.dense_by_form.is_empty());
        let g = KernelTuning::radeon_8060s_g128();
        assert_eq!(g.check(None).unwrap().expert, "G-slice-128");
        assert_eq!(g.expert_layout().unwrap().name(), "t64-dg2");
        assert!(
            KernelTuning::radeon_8060s_standard_order()
                .check(None)
                .unwrap()
                .is_standard()
        );
    }

    #[test]
    fn products_take_the_variant_of_their_form() {
        let v = json!({"moe_kernel_tuning": 1, "dense": {"*": "tile2"},
                       "dense_by_form": {"i4-e4m4/c3072": {"*": "tile4", "8": "tile-rowvec"},
                                         "fp8-e8m0/*": {"4": "tile-word"}}});
        let t = KernelTuning::from_json(&v).unwrap();
        assert_eq!(KernelTuning::from_json(&t.to_json()).unwrap(), t);
        let f8 = t.forms_at(8).unwrap();
        let fb = dense_variant("tile2").unwrap();
        let i4 = WeightFormat::int_e4m4(4);
        assert_eq!(form_key(i4, 3072, RowPlan::WIDE), "i4-e4m4/c3072");
        assert_eq!(
            variant_for_form(&f8, i4, 3072, 18528, RowPlan::WIDE, fb),
            dense_variant("tile-rowvec").unwrap()
        );
        assert_eq!(variant_for_form(&f8, i4, 768, 3072, RowPlan::WIDE, fb), fb);
        let f4 = t.forms_at(4).unwrap();
        assert_eq!(
            variant_for_form(&f4, WeightFormat::FP8, 768, 3072, RowPlan::WIDE, fb),
            dense_variant("tile-word").unwrap()
        );
        let fma =
            json!({"moe_kernel_tuning": 1, "dense_by_form": {"fp8-e8m0/*": {"*": "tile-fma"}}});
        assert!(KernelTuning::from_json(&fma).is_err());
    }

    #[test]
    fn products_drop_what_their_format_or_plan_cannot_take() {
        let w = dense_variant("mirror-word").unwrap();
        assert_eq!(product_variant(w, WeightFormat::FP8, RowPlan::WIDE), w);
        assert_eq!(
            product_variant(w, WeightFormat::BF16, RowPlan::WIDE),
            dense_variant("mirror").unwrap()
        );
        let narrow = RowPlan {
            local_size: 64,
            group_rows: 2,
            ..RowPlan::WIDE
        };
        assert_eq!(
            product_variant(w, WeightFormat::FP8, narrow),
            DenseVariant::Std
        );
    }
}
