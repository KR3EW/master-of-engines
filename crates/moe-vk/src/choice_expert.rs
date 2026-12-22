//! The expert kernels of a chosen variant inside a recorded pass (the
//! mixture-of-experts sublayers and the MTP block).
//!
//! The router of the sublayer writes the item table, the mix table and the
//! workgroup counts; this module turns one [`ExpertVariant`] into the stages
//! that run on them: clearing the masks, the up-projection, the
//! down-projection (indirect), and, for the variant kernels that do not keep
//! them, the per-item statistics of the down-projection (columns and scale
//! blocks read, the counters of [`crate::moe_block::RouterReadback`]). The
//! weighted sum stays with the caller ([`mix_norm_slices_glsl`] for a
//! generation with slices).
//!
//! The variant kernels are those of the search ([`crate::variant::expert`]),
//! text for text; they read the same item and mix tables as the standard
//! kernels and guard every store with the size of its buffer.

use crate::device::{BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::expert::ExpertPlan;
use crate::kernel_choice::ExpertKernel;
use crate::kernelgen::{ExpertShape, ITEM_WORDS, KernelKey, def, header};
use crate::kernels::{CostModel, Kernels};
use crate::moe_block::ExpertBuffers;
use crate::seq::{Stage, Work};
use crate::trunkgen::RouterTables;
use crate::variant::expert::{Down, ExpertVariant, Up, down_cols_glsl, up_lane_glsl};
use crate::variant::rig::{KernelSrc, Mode};
use std::fmt::Write as _;

/// What the router writes into the dispatch counts for a variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouterGroups {
    /// Workgroups along x of the up-projection.
    pub up: u32,
    /// Workgroups along x of the down-projection.
    pub down: u32,
    /// Workgroups along z of the down-projection (slices).
    pub down_z: u32,
}

/// The standard up-projection kernel of a variant (or of the plan, for the
/// standard variant).
fn std_up_key(
    v: ExpertVariant,
    shape: ExpertShape,
    stage: u32,
    plan: ExpertPlan,
    strict: bool,
) -> Option<KernelKey> {
    if v == ExpertVariant::STD {
        return Some(KernelKey::ExpertUp {
            shape,
            rows: stage,
            local_size: plan.up_local_size,
            group_rows: plan.up_group_rows,
            stagger: plan.up_stagger,
            ahead: plan.up_ahead,
            strict,
        });
    }
    match v {
        ExpertVariant::Split {
            up: Up::Std { group_rows },
            ..
        } => Some(KernelKey::ExpertUp {
            shape,
            rows: stage,
            local_size: 64,
            group_rows,
            stagger: 0,
            ahead: 1,
            strict,
        }),
        _ => None,
    }
}

fn std_down_key(
    v: ExpertVariant,
    shape: ExpertShape,
    stage: u32,
    plan: ExpertPlan,
    skip: bool,
    strict: bool,
) -> Option<KernelKey> {
    let local_size = if v == ExpertVariant::STD {
        plan.down_local_size
    } else {
        32
    };
    match v {
        ExpertVariant::Split {
            down: Down::Std, ..
        } => Some(KernelKey::ExpertDown {
            shape,
            rows: stage,
            local_size,
            skip_zero: skip,
            strict,
        }),
        _ => None,
    }
}

/// Checks that a variant can run in the model: split kernels only (the
/// fused kernels belong to a generation the model does not have), the
/// shared memory of the row stage, the slices.
pub fn check(k: ExpertKernel, shape: ExpertShape, stage: u32) -> Result<()> {
    let v = k.variant;
    v.check_stage(shape, stage)?;
    k.layout().check(shape).map_err(Error::Plan)?;
    if k.down_groups.is_some() {
        let r = v.resolve(shape);
        let cols = shape.hidden / r.slices(shape).max(1);
        if !matches!(
            r,
            ExpertVariant::Split {
                down: Down::Cols { .. },
                ..
            }
        ) || stage * cols > 8192
        {
            return Err(Error::Plan(
                "grouped down-projection: column slices and at most 32 KiB of staged inner values"
                    .into(),
            ));
        }
    }
    if let Some(t) = k.t64
        && t.inputs_in_shared
        && stage * shape.latent > 6144
    {
        return Err(Error::Plan(
            "T64 up-projection: the staged inputs exceed 24 KiB".into(),
        ));
    }
    match v {
        ExpertVariant::Split { up: Up::Int8, .. } => Err(Error::Plan(
            "the 8-bit expert variant is not exact and cannot run in the model".into(),
        )),
        ExpertVariant::Fused { .. } => Err(Error::Plan(
            "the fused expert kernels (generation G-slice-64) are not a generation of the model; choose the split kernels"
                .into(),
        )),
        _ => Ok(()),
    }
}

/// The dispatch counts the router writes for `v`.
pub fn router_groups(
    k: ExpertKernel,
    shape: ExpertShape,
    stage: u32,
    plan: ExpertPlan,
    strict: bool,
) -> RouterGroups {
    let v = k.variant.resolve(shape);
    let up = match (k.t64, std_up_key(v, shape, stage, plan, strict)) {
        (None, Some(key)) => key.x_groups(),
        _ => shape.hidden.div_ceil(64),
    };
    let (down, down_z) = match v {
        ExpertVariant::Split {
            down: Down::Cols { local_size, .. },
            ..
        } => (shape.w2_col_words().div_ceil(local_size), v.slices(shape)),
        _ => match std_down_key(v, shape, stage, plan, true, strict) {
            Some(k) => (k.x_groups(), 1),
            None => (1, 1),
        },
    };
    RouterGroups { up, down, down_z }
}

/// Where the expert kernels of one sublayer find their operands.
#[derive(Debug, Clone, Copy)]
pub struct ExpertOperands<'a> {
    /// Name for reports.
    pub label: &'a str,
    /// The kernels.
    pub variant: ExpertKernel,
    /// Block shape.
    pub shape: ExpertShape,
    /// Row stage of the pass.
    pub stage: u32,
    /// Skip the zero columns of `w2`.
    pub skip: bool,
    /// `precise` arithmetic of the standard kernels.
    pub strict: bool,
    /// Plan of the standard kernels.
    pub plan: ExpertPlan,
    /// Buffer holding the expert records.
    pub records: BufferId,
    /// Buffer, word offset and row stride of the latent inputs.
    pub x: (BufferId, u32, u32),
    /// Work buffers of the expert kernels.
    pub eb: &'a ExpertBuffers,
    /// Router region (word offset in the table buffer) and its layout.
    pub tables: (u32, RouterTables),
    /// Mask region (word offset in the mask buffer).
    pub mask_base: u32,
    /// Count source of the item stages (fixed: the item capacity).
    pub items_source: usize,
    /// Time estimates (`None`: zero).
    pub cost: Option<&'a CostModel>,
}

fn words(gpu: &Gpu, b: BufferId) -> Result<u32> {
    u32::try_from(gpu.buffer_bytes(b)? / 4)
        .map_err(|_| Error::Range("expert work buffer beyond 2^32 words".into()))
}

fn variant_pipeline(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    k: &KernelSrc,
) -> Result<crate::device::PipelineId> {
    let spirv = kernels.compiler.spirv(&k.glsl)?;
    gpu.pipeline(&k.id, &spirv)
}

/// One kernel of the expert stages: a standard kernel by its key, or the
/// text of a variant kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExpertSource {
    /// A standard kernel.
    Standard(KernelKey),
    /// A variant kernel.
    Variant(KernelSrc),
}

impl ExpertSource {
    /// The GLSL source.
    pub fn glsl(&self) -> Result<String> {
        match self {
            ExpertSource::Standard(k) => k.glsl(),
            ExpertSource::Variant(k) => Ok(k.glsl.clone()),
        }
    }

    fn pipeline(&self, gpu: &mut Gpu, kernels: &mut Kernels) -> Result<crate::device::PipelineId> {
        match self {
            ExpertSource::Standard(k) => kernels.pipeline(gpu, k),
            ExpertSource::Variant(k) => variant_pipeline(gpu, kernels, k),
        }
    }
}

/// The kernels [`expert_stages`] runs for a variant at a row stage.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpertSources {
    /// Up-projection.
    pub up: ExpertSource,
    /// Down-projection.
    pub down: ExpertSource,
    /// Statistics of a variant down-projection.
    pub stats: Option<KernelSrc>,
}

impl ExpertSources {
    /// All sources, for checks of what the kernels declare against their
    /// text ([`crate::requires`]).
    pub fn glsl(&self) -> Result<Vec<String>> {
        let mut out = vec![self.up.glsl()?, self.down.glsl()?];
        if let Some(s) = &self.stats {
            out.push(s.glsl.clone());
        }
        Ok(out)
    }
}

/// The kernels of the expert stages of `k` in `shape` at row stage `stage`
/// (`skip`: skip the zero columns of `w2`; `strict`: `precise` arithmetic of
/// the standard kernels; `plan`: plan of the standard kernels). No device is
/// involved: the same sources whatever runs them.
pub fn expert_sources(
    k: ExpertKernel,
    shape: ExpertShape,
    stage: u32,
    plan: ExpertPlan,
    skip: bool,
    strict: bool,
) -> Result<ExpertSources> {
    check(k, shape, stage)?;
    let v = k.variant.resolve(shape);
    let ExpertVariant::Split { up, down } = v else {
        return Err(Error::Plan("fused expert kernels are not available".into()));
    };
    let up = match (k.t64, std_up_key(v, shape, stage, plan, strict)) {
        (Some(t), _) => ExpertSource::Variant(crate::variant2::expert::up_t64_glsl(
            shape,
            stage,
            t.prefetch,
            t.inputs_in_shared,
            Mode::Full,
        )),
        (None, Some(key)) => ExpertSource::Standard(key),
        (None, None) => match up {
            Up::Lane { staged, dec } => {
                ExpertSource::Variant(up_lane_glsl(shape, stage, staged, dec, Mode::Full))
            }
            _ => return Err(Error::Plan("expert up-projection: no kernel".into())),
        },
    };
    let down_src = match std_down_key(v, shape, stage, plan, skip, strict) {
        Some(key) => ExpertSource::Standard(key),
        None => match down {
            Down::Cols {
                slice,
                unroll,
                local_size,
                hlds,
                word,
            } => match k.down_groups {
                Some(dg) => {
                    if local_size != crate::variant2::expert::DOWN_LS {
                        return Err(Error::Plan(
                            "grouped down-projection: 96 lanes per workgroup".into(),
                        ));
                    }
                    ExpertSource::Variant(crate::variant2::expert::down_grouped_glsl(
                        shape,
                        stage,
                        dg,
                        slice,
                        skip,
                        Mode::Full,
                    ))
                }
                None => ExpertSource::Variant(down_cols_glsl(
                    shape,
                    stage,
                    slice,
                    unroll,
                    local_size,
                    hlds,
                    word,
                    skip,
                    Mode::Full,
                )),
            },
            Down::Std => return Err(Error::Plan("expert down-projection: no kernel".into())),
        },
    };
    let (up, down_src) = if k.live_rows && (matches!(stage, 2 | 4) || (stage == 3 && k.live_three))
    {
        (
            live::specialize(up, stage)?,
            live::specialize(down_src, stage)?,
        )
    } else {
        (up, down_src)
    };
    if pair::enabled(k, shape, stage, skip) {
        return Ok(ExpertSources {
            up,
            down: ExpertSource::Variant(if stage > 4 {
                pair::joined_wide(shape)?
            } else {
                pair::joined(shape, stage)?
            }),
            stats: Some(pair::stats(shape)?),
        });
    }
    let stats = (!matches!(down, Down::Std)).then(|| StatsKey { shape, skip }.src());
    Ok(ExpertSources {
        up,
        down: down_src,
        stats,
    })
}

/// The stages of the expert kernels: mask clear, up-projection,
/// down-projection, and for variant down-projections the statistics.
pub fn expert_stages(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    o: &ExpertOperands<'_>,
) -> Result<Vec<Stage>> {
    check(o.variant, o.shape, o.stage)?;
    let v = o.variant.variant.resolve(o.shape);
    let es = o.shape;
    let (tb, t) = o.tables;
    let mb = o.mask_base;
    let eb = o.eb;
    let items = o.stage * es.top_k;
    let mask_words = t.max_items() * es.mask_words();
    let up_bytes = u64::from(es.w2_code_offset()) * 4;
    let down_bytes = u64::from(es.record_words() - es.w2_code_offset()) * 4;
    let secs = |bytes: u64| o.cost.map_or(0.0, |c| c.seconds(bytes));
    let groups = router_groups(o.variant, es, o.stage, o.plan, o.strict);
    let mut stages = vec![Stage::Fill {
        buffer: eb.mask,
        offset: u64::from(mb) * 4,
        bytes: u64::from(mask_words) * 4,
        value: 0,
    }];
    let sources = expert_sources(o.variant, es, o.stage, o.plan, o.skip, o.strict)?;
    // Up-projection.
    let up_pipe = sources.up.pipeline(gpu, kernels)?;
    let mut pc = [0u32; PC_WORDS];
    pc[1] = tb + t.items();
    pc[4] = o.x.1;
    pc[5] = o.x.2;
    pc[6] = 0;
    pc[7] = mb;
    pc[8] = words(gpu, eb.hidden)?;
    pc[9] = mb + mask_words;
    stages.push(Stage::Indirect {
        work: Work {
            label: format!("{} experts up", o.label),
            pipeline: up_pipe,
            buffers: [o.records, o.x.0, eb.hidden, eb.mask, eb.tables],
            pc,
            x_groups: groups.up,
            max_units: items,
            seconds_per_unit: secs(up_bytes),
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: o.items_source,
        },
        args: eb.tables,
        args_offset: u64::from(tb + t.up_args()) * 4,
    });
    // Down-projection.
    let mut pc = [0u32; PC_WORDS];
    pc[1] = tb + t.items();
    pc[2] = 0;
    pc[3] = 0;
    pc[4] = mb;
    if matches!(sources.down, ExpertSource::Standard(_)) {
        pc[5] = mb + mask_words;
    } else {
        pc[5] = words(gpu, eb.z)?;
        let need = u64::from(items) * u64::from(v.slices(es)) * u64::from(es.latent);
        if need > u64::from(pc[5]) {
            return Err(Error::Plan(format!(
                "{}: the expert output buffer holds {} words, the variant needs {need}",
                o.label, pc[5]
            )));
        }
    }
    let down_pipe = sources.down.pipeline(gpu, kernels)?;
    stages.push(Stage::Indirect {
        work: Work {
            label: format!("{} experts down", o.label),
            pipeline: down_pipe,
            buffers: [o.records, eb.hidden, eb.z, eb.mask, eb.tables],
            pc,
            x_groups: groups.down,
            max_units: items,
            seconds_per_unit: secs(down_bytes),
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: o.items_source,
        },
        args: eb.tables,
        args_offset: u64::from(tb + t.down_args()) * 4,
    });
    if let Some(stats) = &sources.stats {
        let pipe = variant_pipeline(gpu, kernels, stats)?;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = tb + t.up_args() + 1;
        pc[2] = tb + t.items();
        pc[3] = 0;
        pc[4] = mb + mask_words;
        if pair::enabled(o.variant, es, o.stage, o.skip) {
            pair::combine(&mut stages, tb + t.up_args())?;
            pc[5] = mb;
        }
        stages.push(Stage::Work(Work {
            label: format!("{} experts statistics", o.label),
            pipeline: pipe,
            buffers: [eb.hidden, eb.mask, eb.tables, eb.tables, eb.tables],
            pc,
            x_groups: 1,
            max_units: items,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: o.items_source,
        }));
    }
    Ok(stages)
}

/// Statistics kernel: per item, the columns of `w2` and the scale blocks a
/// down-projection with zero skipping reads (a column is read when one of
/// the item's rows has a non-zero inner value, a block when one of its
/// columns is), written where the standard down-projection writes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StatsKey {
    /// Block shape.
    pub shape: ExpertShape,
    /// Zero columns are skipped (else every column counts).
    pub skip: bool,
}

impl StatsKey {
    /// Identifier and source. Unit = one item; binding 1 the inner values,
    /// 2 the mask buffer, 3 the table buffer. p1 word of the item count, p2
    /// item table base, p3 inner-value base, p4 statistics base.
    pub fn src(&self) -> KernelSrc {
        let id = format!(
            "expert-stats/{}/{}",
            self.shape.name(),
            if self.skip { "skip" } else { "dense" }
        );
        let mut s = header(64, true, &id);
        def(&mut s, "HIDDEN", self.shape.hidden);
        def(&mut s, "ITEM_WORDS", ITEM_WORDS);
        def(&mut s, "SKIP", u32::from(self.skip));
        s.push_str(STATS_BODY);
        KernelSrc { id, glsl: s }
    }
}

const STATS_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float h[]; } H;
layout(std430, set = 0, binding = 2) buffer B2 { uint m[]; } M;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;

shared uint cnt[2];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint item = FIRST + gl_WorkGroupID.y;
    if (item >= T.t[pc.p[1]]) return;
    if (lane == 0u) { cnt[0] = 0u; cnt[1] = 0u; }
    barrier();
    uint ib = pc.p[2] + item * ITEM_WORDS;
    uint m = T.t[ib + 1u];
    uint slot = T.t[ib + 2u];
    uint ncol = 0u;
    uint nblk = 0u;
    for (uint b = lane; b < HIDDEN / 32u; b += LS) {
#if SKIP == 1
        uint bits = 0u;
        for (uint n = 0u; n < m; n++) {
            uint hb = pc.p[3] + (slot + n) * HIDDEN + b * 32u;
            for (uint c = 0u; c < 32u; c++) {
                if (H.h[hb + c] != 0.0) bits |= 1u << c;
            }
        }
#else
        uint bits = 0xFFFFFFFFu;
#endif
        ncol += uint(bitCount(bits));
        nblk += (bits != 0u) ? 1u : 0u;
    }
    atomicAdd(cnt[0], ncol);
    atomicAdd(cnt[1], nblk);
    barrier();
    if (lane == 0u) {
        M.m[pc.p[4] + item * 2u] = cnt[0];
        M.m[pc.p[4] + item * 2u + 1u] = cnt[1];
    }
}
"#;

/// Expert mix and latent norm over the slice sums of a generation with
/// slices: per chosen expert, the slice sums are added in ascending slice
/// order from `+0.0` before the router weight multiplies them (the order of
/// `moe_twin::variant::block_variant`); everything else as the standard
/// mix-and-norm kernel. Same bindings and push constants.
pub fn mix_norm_slices_glsl(
    latent: u32,
    top_k: u32,
    eps_bits: u32,
    slices: u32,
) -> Result<KernelSrc> {
    if latent == 0 || !latent.is_multiple_of(4) || !(1..=32).contains(&top_k) || slices == 0 {
        return Err(Error::Plan(format!(
            "mix-norm: latent {latent} (multiple of 4), top {top_k} (1..=32), slices {slices}"
        )));
    }
    let ls = crate::trunkgen::READ_LS;
    let id = format!("mix-norm/l{latent}-k{top_k}-e{eps_bits:08x}/ls{ls}/slices{slices}");
    let mut s = header(ls, true, &id);
    def(&mut s, "LATENT", latent);
    def(&mut s, "TOPK", top_k);
    def(&mut s, "NSLICES", slices);
    let hex = |s: &mut String, name: &str, v: f32| {
        let _ = writeln!(s, "#define {name} uintBitsToFloat(0x{:08x}u)", v.to_bits());
    };
    hex(&mut s, "M_EPS", f32::from_bits(eps_bits));
    hex(&mut s, "M_INV_D", 1.0 / latent as f32);
    s.push_str(&crate::mathfn::glsl());
    let old = "            precise float term = uintBitsToFloat(T.t[mb + 3u + 2u * k]) * Z.z[pc.p[2] + T.t[mb + 2u + 2u * k] * LATENT + i];";
    let new = "            precise float zs = 0.0;
            for (uint sl = 0u; sl < NSLICES; sl++) {
                zs += Z.z[pc.p[2] + (T.t[mb + 2u + 2u * k] * NSLICES + sl) * LATENT + i];
            }
            precise float term = uintBitsToFloat(T.t[mb + 3u + 2u * k]) * zs;";
    if !crate::trunkgen::MIX_NORM_BODY.contains(old) {
        return Err(Error::Plan("mix-norm: the standard body changed".into()));
    }
    s.push_str(&crate::trunkgen::MIX_NORM_BODY.replace(old, new));
    Ok(KernelSrc { id, glsl: s })
}

/// A pipeline of a kernel source (identifier and GLSL).
pub fn pipeline_of(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    k: &KernelSrc,
) -> Result<crate::device::PipelineId> {
    variant_pipeline(gpu, kernels, k)
}

#[path = "expert_live.rs"]
pub mod live;
#[path = "expert_pair.rs"]
pub(crate) mod pair;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_rows_preserve_profile_layout_and_order() -> Result<()> {
        use crate::kernel_choice::{KernelTuning, expert_variant};
        let shape = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        let tuned = expert_variant("t64+dg2-live")?;
        let mix_variant = expert_variant("t64+dg2-live-mix")?;
        assert_eq!(tuned.layout(), mix_variant.layout());
        assert!(mix_variant.wide_mix && !tuned.wide_mix);
        let mix = live::wide_mix(1e-5f32.to_bits())?;
        assert_eq!(
            crate::requires::scan_shared_bytes(&mix.glsl),
            Some(live::MIX_SHARED)
        );
        for stage in [1, 2, 3, 4, 8] {
            let profile = KernelTuning::radeon_8060s_g128().expert_at(stage)?;
            assert_eq!(profile, expert_variant("t64+dg2")?);
            assert_eq!(profile.layout(), tuned.layout());
            assert_eq!(profile.order(shape), tuned.order(shape));
            let src = |k| expert_sources(k, shape, stage, ExpertPlan::DEFAULT, true, true)?.glsl();
            let a = src(profile)?;
            let b = src(tuned)?;
            assert_eq!(a == b, !matches!(stage, 2 | 4));
            let c = src(expert_variant("t64+dg2-live-mix-r3")?)?;
            assert_eq!(a == c, !matches!(stage, 2..=4));
            for i in 0..2 {
                assert_eq!(
                    crate::requires::scan_glsl(&a[i]),
                    crate::requires::scan_glsl(&b[i])
                );
            }
        }
        Ok(())
    }
    #[test]
    fn the_slice_mix_differs_from_the_standard_only_in_the_sum() {
        let k = mix_norm_slices_glsl(768, 10, 1e-5f32.to_bits(), 32).unwrap();
        assert!(k.glsl.contains("NSLICES 32"));
        assert!(k.glsl.contains(&k.id));
        let s = StatsKey {
            shape: ExpertShape {
                latent: 768,
                hidden: 4096,
                top_k: 10,
            },
            skip: true,
        }
        .src();
        assert!(s.glsl.contains("HIDDEN 4096"));
    }

    /// The expert variants declare no subgroup operation and at most 32 KiB
    /// of workgroup memory ([`crate::kernel_choice::KernelTuning::requires`]).
    /// Held against the text of every kernel a variant of the catalogue runs,
    /// in the shapes of the real model and of the test models, at every row
    /// stage the variant accepts; with them the kernels that are the same
    /// for every variant (statistics, the mix over slices).
    #[test]
    fn the_expert_variants_declare_what_their_sources_need() {
        use crate::kernel_choice::{KernelTuning, expert_catalogue};
        use crate::requires::{Limits, Requires, scan_glsl, scan_shared_bytes};
        let shapes = [
            ExpertShape {
                latent: 768,
                hidden: 4096,
                top_k: 10,
            },
            ExpertShape {
                latent: 32,
                hidden: 64,
                top_k: 10,
            },
        ];
        let mut kernels = 0;
        let mut largest = 0;
        for (name, k) in expert_catalogue() {
            // What the choice of this variant declares.
            let s = |v: &str| [v, v, v, v].map(str::to_string);
            let tuning = KernelTuning {
                name: name.into(),
                expert: s(name),
                ..KernelTuning::standard()
            };
            let declared = tuning
                .requires()
                .into_iter()
                .filter(|(what, _)| what.starts_with("expert"))
                .fold(Requires::NONE, |all, (_, r)| all.and(r));
            for shape in shapes {
                for stage in [1, 2, 3, 4, 8] {
                    let Ok(sources) =
                        expert_sources(k, shape, stage, ExpertPlan::DEFAULT, true, true)
                    else {
                        // The variant does not run in this shape or stage.
                        continue;
                    };
                    for glsl in sources.glsl().unwrap() {
                        let found = scan_glsl(&glsl);
                        let what = format!("{name}, {}, stage {stage}", shape.name());
                        assert_eq!(found.min_subgroup, 0, "{what}: a fixed subgroup width");
                        assert_eq!(
                            found.subgroup_ops & !declared.subgroup_ops,
                            0,
                            "{what}: undeclared subgroup operations"
                        );
                        let shared = scan_shared_bytes(&glsl)
                            .unwrap_or_else(|| panic!("{what}: workgroup memory not readable"));
                        // The standard kernels of a variant need nothing declared:
                        // every device offers what they take.
                        let limit = if name == "std" {
                            16 << 10
                        } else {
                            declared.shared_bytes
                        };
                        assert!(
                            shared <= limit,
                            "{what}: {shared} bytes of workgroup memory, declared {limit}"
                        );
                        largest = largest.max(shared);
                        kernels += 1;
                    }
                }
            }
            // A device that offers what is declared is not refused.
            if name != "std" {
                let offers = Limits {
                    subgroup_size: 4,
                    subgroup_ops: declared.subgroup_ops,
                    shared_bytes: declared.shared_bytes,
                };
                assert!(tuning.unmet(&offers).is_none(), "{name}");
            }
        }
        eprintln!(
            "{kernels} kernels of the expert variants read back, the largest takes {largest} bytes of workgroup memory"
        );
        assert!(kernels > 100, "{kernels} kernels read back");
        assert!(
            largest > 16 << 10,
            "the largest kernel takes {largest} bytes"
        );
        for slices in [1, 32, 128] {
            let k = mix_norm_slices_glsl(768, 10, 1e-5f32.to_bits(), slices).unwrap();
            assert_eq!(scan_glsl(&k.glsl).subgroup_ops, 0);
            assert!(scan_shared_bytes(&k.glsl).unwrap() <= 16 << 10);
        }
    }
}
