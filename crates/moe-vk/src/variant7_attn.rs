//! Sixth-round measurement helpers and variants: the attention sublayer at
//! long context split into its stages, and the router with its grouping in
//! parallel.
//!
//! * [`AttnStages`]: the attention sublayer of the model's shape through the
//!   production module [`crate::attn::AttnOp`], recorded twice: once as the
//!   model records it, once with every dispatch in a submission of its own
//!   (a cost model whose dispatch estimate fills most of the budget), so a
//!   measured pass gives the duration of every stage. The stage of every
//!   submission comes from the module's own stage list
//!   ([`crate::attn::AttnOp::build_stages`]) and the planner
//!   ([`crate::seq::plan`]).
//! * [`AttnGrid`]: the same sublayer as a program of the stages the module
//!   builds ([`crate::attn::AttnOp::build_stages`], [`crate::attn::AttnOp::prepare`]),
//!   once with the standard kernels and once with the indexer's selection
//!   kernels (`idx-hist`, `idx-count`, `idx-compact`) taking their rows from
//!   the grid instead of a loop: workgroup `x` handles rows `x, x + X, ...`.
//!   Every row has its own histogram, threshold, counts and selection, and
//!   the histograms are counts, so the selection, the attention and its
//!   output keep their bits ([`indexer_rows_in_grid`]).
//! * [`router_group`]: the side-by-side router of the fifth round with the
//!   grouping of the chosen experts into items done by all lanes: the rank
//!   of every `(expert, row)` key is the number of smaller keys (all keys
//!   differ: a row chooses an expert once), items start where the expert
//!   changes. Every word of the table ends with the value the standard
//!   router leaves in it.

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::attn::{AttnOp, AttnShape, AttnSpec, RMAX};
use crate::attn::{AttnPlacement, AttnSources, dense_stages};
use crate::device::{BufferId, Gpu, RunMode};
use crate::error::{Error, Result};
use crate::indexer::IdxKernel;
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::kernels::{CostModel, Kernels};
use crate::kvstore::{KvStore, StoreExport, StorePrecision, StoreShape};
use crate::seq::{Planned, Program, Stage};
use crate::synth::random_vec;
use crate::variant::rig::KernelSrc;
use crate::variant4::big::{AttnFormats, attention_weights, chain};
use crate::variant4::small::SmallShape;

/// Duration of one stage in a measured pass.
#[derive(Debug, Clone, PartialEq)]
pub struct StageTime {
    /// Label of the stage (the module's label, or `wo` for the output
    /// projection the module appends).
    pub label: String,
    /// Seconds of its submission.
    pub seconds: f64,
}

/// One measured pass.
#[derive(Debug, Clone, PartialEq)]
pub struct AttnRun {
    /// Seconds of the whole pass.
    pub total_s: f64,
    /// Submissions.
    pub submissions: u32,
    /// Dispatches with work.
    pub dispatches: u32,
    /// Per submission (only for the split recording).
    pub stages: Vec<StageTime>,
    /// Bytes of indexer keys read.
    pub indexer_bytes: u64,
    /// Bytes of key/value records gathered.
    pub gather_bytes: u64,
    /// Rows that selected (context above `topk`).
    pub selecting: u32,
}

/// The attention sublayer for one context, recorded as the model records it
/// and split into stages, for the row stages 1, 2 and 4.
pub struct AttnStages {
    arena: Arena,
    store: KvStore,
    ops: Vec<(u32, AttnOp, AttnOp, Vec<Vec<String>>)>,
    x: BufferId,
    y: BufferId,
    tab: BufferId,
    /// Bytes of the projection weights a pass reads.
    pub weight_bytes: u64,
}

fn labels_of(stages: &[Stage], budget: f64, spd: f64) -> Result<Vec<Vec<String>>> {
    let plan = crate::seq::plan(stages, budget, spd)?;
    Ok(plan
        .submissions
        .iter()
        .map(|sub| {
            sub.iter()
                .filter_map(|p| match p {
                    Planned::Dispatch { stage, .. } => Some(match &stages[*stage] {
                        Stage::Work(w) => w.label.clone(),
                        Stage::Indirect { work, .. } => work.label.clone(),
                        _ => "other".to_string(),
                    }),
                    _ => None,
                })
                .collect()
        })
        .collect())
}

impl AttnStages {
    /// Builds the sublayer with a store of `context - 1` earlier tokens in
    /// `precision`.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        formats: AttnFormats,
        precision: StorePrecision,
        context: u32,
    ) -> Result<AttnStages> {
        let shape = AttnShape::NANO;
        let w = attention_weights(&shape, formats, 0xA77);
        let weight_bytes = w.qkv.words.len() as u64 * 4 + w.wo.words.len() as u64 * 4;
        let mut plan = ArenaPlan::for_device(gpu.caps())?;
        let at = w.place(&mut plan, "attn")?;
        let mut arena = Arena::create(gpu, plan)?;
        w.upload(gpu, kernels, &mut arena, &at, UploadMode::Direct)?;
        let d = shape.dim as usize;
        let x = gpu.create_buffer(8 * d as u64 * 4)?;
        let y = gpu.create_buffer(8 * d as u64 * 4)?;
        let tab = gpu.create_buffer(64)?;
        gpu.write_f32(x, 0, &random_vec(8 * d, 1.0, 4))?;
        let max_context = context.next_multiple_of(256) + 256;
        let mut store = KvStore::new(
            gpu,
            StoreShape {
                key_dim: shape.head_dim,
                idx_dim: shape.idx_dim,
                page_tokens: 256,
                pages_per_buffer: max_context / 256,
                max_rows: RMAX,
                precision,
            },
        )?;
        store.open(1)?;
        let n = context.max(2) as usize - 1;
        store.import(
            gpu,
            1,
            &StoreExport {
                len: n as u64,
                k: random_vec(n * shape.head_dim as usize, 1.0, 1),
                v: random_vec(n * shape.head_dim as usize, 1.0, 2),
                ki: random_vec(n * shape.idx_dim as usize, 1.0, 3),
            },
        )?;
        let budget = gpu.config().budget_s;
        let normal = CostModel::default();
        // A dispatch estimate of 60 % of the budget: two dispatches never
        // share a submission.
        let split = CostModel {
            seconds_per_dispatch: 0.6 * budget,
            ..CostModel::default()
        };
        let mut ops = Vec::new();
        for stage in [1u32, 2, 4] {
            let spec = AttnSpec {
                shape,
                weights: at,
                norms: w.norms.clone(),
                stage,
                max_context,
                plan: RowPlan::WIDE,
                strict: true,
                x,
                x_base: 0,
                y,
                y_base: 0,
            };
            let a = AttnOp::new(gpu, kernels, &arena, &store, spec.clone(), &normal)?;
            let b = AttnOp::new(gpu, kernels, &arena, &store, spec, &split)?;
            let (stages, _) = b.build_stages(gpu, kernels, &arena, &store, stage, tab)?;
            let labels = labels_of(&stages, budget, split.seconds_per_dispatch)?;
            ops.push((stage, a, b, labels));
        }
        Ok(AttnStages {
            arena,
            store,
            ops,
            x,
            y,
            tab,
            weight_bytes,
        })
    }

    /// One pass of `live` rows on the smallest stage that holds them, as the
    /// model records it (`split == false`) or split into stages.
    pub fn run(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        live: u32,
        split: bool,
    ) -> Result<AttnRun> {
        let (_, a, b, labels) = self
            .ops
            .iter_mut()
            .find(|(s, ..)| *s >= live)
            .ok_or_else(|| Error::Range(format!("attention stages: no stage for {live} rows")))?;
        let op = if split { b } else { a };
        let pass = op.run(
            gpu,
            kernels,
            &self.arena,
            &mut self.store,
            &chain(live as usize),
            RunMode::Measured,
        )?;
        let stages = if split {
            pass.stats
                .seconds
                .iter()
                .enumerate()
                .map(|(i, s)| StageTime {
                    label: labels
                        .get(i)
                        .map(|l| l.join("+"))
                        .filter(|l| !l.is_empty())
                        .unwrap_or_else(|| "wo".to_string()),
                    seconds: *s,
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(AttnRun {
            total_s: pass.stats.total_s,
            submissions: pass.stats.submissions,
            dispatches: pass.stats.dispatches,
            stages,
            indexer_bytes: pass.indexer_bytes,
            gather_bytes: pass.gather_bytes,
            selecting: pass.selecting,
        })
    }

    /// Releases everything.
    pub fn free(self, gpu: &mut Gpu) {
        for (_, a, b, _) in self.ops {
            a.free(gpu);
            b.free(gpu);
        }
        self.store.free(gpu);
        self.arena.free(gpu);
        gpu.destroy_buffer(self.x);
        gpu.destroy_buffer(self.y);
        gpu.destroy_buffer(self.tab);
    }
}

/// The text of a selection kernel of the indexer with its rows taken from
/// the grid (`None` for the other kernels).
pub fn indexer_rows_in_grid(k: IdxKernel, glsl: &str, id: &str) -> Option<KernelSrc> {
    if !matches!(k, IdxKernel::Hist | IdxKernel::Count | IdxKernel::Compact) {
        return None;
    }
    let old = "for (uint r = 0u; r < LIVE; r++) {";
    if glsl.matches(old).count() != 1 {
        return None;
    }
    let vid = format!("variant7/{id}/rows-in-grid");
    let text = glsl.replace(
        old,
        "for (uint r = gl_WorkGroupID.x; r < LIVE; r += gl_NumWorkGroups.x) {",
    );
    Some(KernelSrc {
        id: vid.clone(),
        glsl: text.replace(id, &vid),
    })
}

/// The attention sublayer as two programs of the module's stages: standard
/// and with the selection kernels' rows in the grid.
pub struct AttnGrid {
    arena: Arena,
    store: KvStore,
    entries: Vec<GridEntry>,
    x: BufferId,
    y: BufferId,
    /// Kernels of the variant (for the cache).
    pub variant_kernels: Vec<KernelSrc>,
}

struct GridEntry {
    stage: u32,
    op: AttnOp,
    tab: BufferId,
    src: AttnSources,
    std_prog: Program,
    var_prog: Program,
}

/// Output of one pass: the attention output of the live rows and their
/// selections.
#[derive(Debug, Clone, PartialEq)]
pub struct GridOut {
    /// Output words of the live rows.
    pub y: Vec<u32>,
    /// Selected positions of the live rows.
    pub selection: Vec<u32>,
    /// Seconds of the pass.
    pub seconds: f64,
    /// Submissions of the pass.
    pub submissions: u32,
}

impl AttnGrid {
    /// Builds the sublayer and both programs for the row stages 1, 2, 4.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        formats: AttnFormats,
        precision: StorePrecision,
        context: u32,
    ) -> Result<AttnGrid> {
        let shape = AttnShape::NANO;
        let w = attention_weights(&shape, formats, 0xA78);
        let mut plan = ArenaPlan::for_device(gpu.caps())?;
        let at: AttnPlacement = w.place(&mut plan, "attn")?;
        let mut arena = Arena::create(gpu, plan)?;
        w.upload(gpu, kernels, &mut arena, &at, UploadMode::Direct)?;
        let d = shape.dim as usize;
        let x = gpu.create_buffer(8 * d as u64 * 4)?;
        let y = gpu.create_buffer(8 * d as u64 * 4)?;
        gpu.write_f32(x, 0, &random_vec(8 * d, 1.0, 5))?;
        let max_context = context.next_multiple_of(256) + 256;
        let mut store = KvStore::new(
            gpu,
            StoreShape {
                key_dim: shape.head_dim,
                idx_dim: shape.idx_dim,
                page_tokens: 256,
                pages_per_buffer: max_context / 256,
                max_rows: RMAX,
                precision,
            },
        )?;
        store.open(1)?;
        let n = context.max(2) as usize - 1;
        store.import(
            gpu,
            1,
            &StoreExport {
                len: n as u64,
                k: random_vec(n * shape.head_dim as usize, 1.0, 11),
                v: random_vec(n * shape.head_dim as usize, 1.0, 12),
                ki: random_vec(n * shape.idx_dim as usize, 1.0, 13),
            },
        )?;
        let cost = CostModel::default();
        let mut entries = Vec::new();
        let mut variant_kernels: Vec<KernelSrc> = Vec::new();
        for stage in [1u32, 2, 4] {
            let spec = AttnSpec {
                shape,
                weights: at,
                norms: w.norms.clone(),
                stage,
                max_context,
                plan: RowPlan::WIDE,
                strict: true,
                x,
                x_base: 0,
                y,
                y_base: 0,
            };
            let op = AttnOp::new(gpu, kernels, &arena, &store, spec, &cost)?;
            let tab = gpu.create_io_buffer(u64::from(op.table_words(&store)) * 4)?;
            let (mut stages, mut src) =
                op.build_stages(gpu, kernels, &arena, &store, stage, tab)?;
            let mut sources = src.sources as u32;
            let (act, mx) = op.mixed();
            let wo = dense_stages(
                gpu,
                kernels,
                &arena,
                at.wo,
                stage,
                RowPlan::WIDE,
                true,
                (act, mx),
                (y, 0),
                &cost,
                true,
                &mut sources,
                &mut stages,
            )?;
            src.dense.extend(wo);
            src.sources = sources as usize;
            let std_prog = Program::build(gpu, &stages, cost.seconds_per_dispatch)?;
            // The variant: the selection kernels' pipelines swapped, rows in x.
            let l = *op.layout();
            let mut var_stages = stages.clone();
            for k in [IdxKernel::Hist, IdxKernel::Count, IdxKernel::Compact] {
                let id = k.id(&l, true);
                let v = indexer_rows_in_grid(k, &k.glsl(&l, true), &id).ok_or_else(|| {
                    Error::Plan(format!("indexer kernel {id}: row loop not found"))
                })?;
                let spirv = kernels.compiler.spirv(&v.glsl)?;
                let p = gpu.pipeline(&v.id, &spirv)?;
                let label = match k {
                    IdxKernel::Hist => "idx-hist",
                    IdxKernel::Count => "idx-count",
                    _ => "idx-compact",
                };
                let mut swapped = 0;
                for st in &mut var_stages {
                    if let Stage::Work(wk) = st
                        && wk.label == label
                    {
                        wk.pipeline = p;
                        wk.x_groups = stage;
                        swapped += 1;
                    }
                }
                if swapped == 0 {
                    return Err(Error::Plan(format!("stage `{label}` not found")));
                }
                if !variant_kernels.iter().any(|x| x.id == v.id) {
                    variant_kernels.push(v);
                }
            }
            let var_prog = Program::build(gpu, &var_stages, cost.seconds_per_dispatch)?;
            entries.push(GridEntry {
                stage,
                op,
                tab,
                src,
                std_prog,
                var_prog,
            });
        }
        Ok(AttnGrid {
            arena,
            store,
            entries,
            x,
            y,
            variant_kernels,
        })
    }

    /// One pass of `live` rows with the standard program or the variant.
    pub fn run(&mut self, gpu: &mut Gpu, live: u32, variant: bool) -> Result<GridOut> {
        let e = self
            .entries
            .iter()
            .find(|e| e.stage >= live)
            .ok_or_else(|| Error::Range(format!("attention grid: no stage for {live} rows")))?;
        let rows = chain(live as usize);
        let prep = e.op.prepare(gpu, &mut self.store, &rows, &e.src, e.tab)?;
        let prog = if variant { &e.var_prog } else { &e.std_prog };
        let d = AttnShape::NANO.dim;
        gpu.write_u32(self.y, 0, &vec![0x7FC0_0000; (live * d) as usize])?;
        let stats = prog.run(gpu, &prep.counts, live, RunMode::Measured)?;
        let y = gpu.read_u32(self.y, 0, (live * d) as usize)?;
        let pass = self.store.plan_pass(&rows)?.clone();
        let mut selection = Vec::new();
        for (r, row) in pass.rows.iter().enumerate() {
            selection.extend(e.op.read_selection(gpu, r as u32, row.context())?);
        }
        Ok(GridOut {
            y,
            selection,
            seconds: stats.total_s,
            submissions: stats.submissions,
        })
    }

    /// Releases everything.
    pub fn free(self, gpu: &mut Gpu) {
        for e in self.entries {
            e.std_prog.free(gpu);
            e.var_prog.free(gpu);
            gpu.destroy_buffer(e.tab);
            e.op.free(gpu);
        }
        self.store.free(gpu);
        self.arena.free(gpu);
        gpu.destroy_buffer(self.x);
        gpu.destroy_buffer(self.y);
    }
}

/// The formats of the attention of `fast-v0`.
pub fn fast_attn() -> AttnFormats {
    AttnFormats {
        main: WeightFormat::int_e4m4(6),
        indexer: WeightFormat::int_e4m4(8),
    }
}

/// The router with rows side by side and the grouping in parallel.
pub fn router_group(sh: &SmallShape) -> Result<KernelSrc> {
    let rows = crate::variant5::small::router_rows(sh)?;
    let cut = rows
        .glsl
        .find("    if (lid != 0u) return;\n    uint cnt = 0u;")
        .ok_or_else(|| Error::Plan("router: grouping not found".into()))?;
    let mut glsl = rows.glsl[..cut].to_string();
    glsl.push_str(GROUP_BODY);
    let id = rows.id.replace("/rows", "/rows-group");
    glsl = glsl.replace(&rows.id, &id);
    Ok(KernelSrc { id, glsl })
}

/// Grouping by all lanes. Entry `l < m * TOPK` is choice `l % TOPK` of row
/// `l / TOPK`; its key `(expert << 3) | row` is unique. The standard router
/// sorts the keys, opens an item where the expert changes and, per entry at
/// position `c` of its item, writes the row into the slots `c..RMAX` of the
/// item: so slot `j` ends with the row of entry `j` of the item for `j` below
/// the item's count and with the row of its last entry above.
const GROUP_BODY: &str = r#"    uint cnt = m * TOPK;
    // Ranks: the position of every key in ascending order.
    if (lid < cnt) {
        uint key = (sel[lid] << 3u) | (lid / TOPK);
        uint rank = 0u;
        for (uint j = 0u; j < cnt; j++) {
            uint o = (sel[j] << 3u) | (j / TOPK);
            if (o < key) rank++;
        }
        ord[rank] = (key << 8u) | lid;
    }
    barrier();
    if (lid < cnt) {
        uint k = lid;
        uint e = ord[k] >> 11u;
        uint r = (ord[k] >> 8u) & 7u;
        uint src = ord[k] & 255u;
        // Item index: number of item starts at or before k, minus one; the
        // item's first entry; its length.
        uint items_before = 0u;
        uint first = 0u;
        for (uint j = 1u; j <= k; j++) {
            if ((ord[j] >> 11u) != (ord[j - 1u] >> 11u)) { items_before++; first = j; }
        }
        uint last = k;
        while (last + 1u < cnt && (ord[last + 1u] >> 11u) == e) last++;
        uint c = k - first;
        uint ib = tb + T_ITEMS + items_before * ITEM_WORDS;
        if (k == first) {
            T.t[ib] = pc.p[5] + e * pc.p[6];
            T.t[ib + 1u] = last - first + 1u;
            T.t[ib + 2u] = first;
            T.t[ib + 3u] = 0u;
        }
        T.t[ib + 4u + c] = r;
        if (k == last) {
            for (uint j = c + 1u; j < RMAX; j++) T.t[ib + 4u + j] = r;
        }
        T.t[tb + T_MIX + r * MIXW + 2u + 2u * (src % TOPK)] = k;
        if (k == cnt - 1u) {
            uint items = items_before + 1u;
            T.t[tb + 0u] = pc.p[8];
            T.t[tb + 1u] = items;
            T.t[tb + 2u] = 1u;
            T.t[tb + 4u] = pc.p[9];
            T.t[tb + 5u] = items;
            T.t[tb + 6u] = 1u;
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grouping_router_generates() {
        let k = router_group(&SmallShape::NANO).unwrap();
        assert!(k.id.ends_with("rows-group"));
        assert!(k.glsl.contains("ord[rank]"));
        assert!(!k.glsl.contains("while (j > 0u && ord[j - 1u] > key)"));
    }
}
