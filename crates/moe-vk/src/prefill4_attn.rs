//! Attention of a prefill chunk, measured stage by stage, and variants of
//! its stages that keep every bit (the selection is exact: any correct
//! algorithm gives the same positions in the same order).
//!
//! The rig runs one attention layer of a query batch of `rows` rows at the
//! end of a context of `context` positions with random indexer keys,
//! queries, keys and values, in the layout of the prefill path: indexer
//! scores (untiled, or tiles of query rows), exact selection of the best
//! `topk` positions, the attention over the selected records in chunks of
//! 64, the combination of the chunks.
//!
//! Variants:
//!
//! * **Scores in tiles** of 4, 8 or 16 query rows (each key read once per
//!   tile; the kernel of the prefill path, option `indexer_tile`).
//! * **Selection with subgroup scans** (`select-scan`): the radix rounds of
//!   the prefill kernel unchanged; the compaction of every block of 256
//!   positions with subgroup prefix sums and one exchange of subgroup totals
//!   (2 barriers per block) instead of two scans over workgroup memory with
//!   16 barriers each. Same positions, same order: checked against the
//!   prefill kernel on every run.

use serde_json::{Value, json};

use crate::device::{BufferId, Gpu, PC_WORDS, PipelineId};
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use crate::prefill::attn::{LS_SCORE_TILED, PfAttnKernel, PfAttnKey};
use crate::prefill::ops::{Cut, Live, Piece, work};
use crate::prefill::plan::{Group, Recorded, no_hook, plan};
use moe_twin::attn::AttnShape;

/// The compaction of the selection kernel of the prefill path, from its
/// comment to the end of the kernel (replaced by [`SELECT_SCAN_TAIL`]).
const SELECT_TAIL_MARK: &str = "    // prefix is the threshold key;";

/// The compaction with subgroup scans.
const SELECT_SCAN_TAIL: &str = r#"    // prefix is the threshold key; `want` ties at the threshold are taken,
    // the lowest positions first. Per block of LS positions: prefix sums of
    // "above" and "tie" within each subgroup, the subgroup totals through
    // workgroup memory; a lane's index is the takes before it.
    uint tie_run = 0u;
    uint sel_run = 0u;
    uint sgi = gl_SubgroupID;
    for (uint s0 = 0u; s0 < cnt; s0 += LS) {
        uint s = s0 + lane;
        uint k = s < cnt ? skey(SC.s[sb + s]) : 0u;
        uint gt = (s < cnt && k > prefix) ? 1u : 0u;
        uint eq = (s < cnt && k == prefix) ? 1u : 0u;
        uint gt_x = subgroupExclusiveAdd(gt);
        uint eq_x = subgroupExclusiveAdd(eq);
        uint gt_sg = subgroupAdd(gt);
        uint eq_sg = subgroupAdd(eq);
        if (subgroupElect()) {
            sg_gt[sgi] = gt_sg;
            sg_eq[sgi] = eq_sg;
        }
        barrier();
        uint gt_off = 0u;
        uint eq_off = 0u;
        uint gt_total = 0u;
        uint eq_total = 0u;
        for (uint i = 0u; i < gl_NumSubgroups; i++) {
            uint g = sg_gt[i];
            uint e = sg_eq[i];
            if (i < sgi) {
                gt_off += g;
                eq_off += e;
            }
            gt_total += g;
            eq_total += e;
        }
        uint room = want > tie_run ? want - tie_run : 0u;
        uint eq_before = eq_off + eq_x;
        uint take = gt | ((eq == 1u && eq_before < room) ? 1u : 0u);
        if (take == 1u) AWU.u[pc.p[10] + u * TOPK + sel_run + gt_off + gt_x + min(eq_before, room)] = s;
        sel_run += gt_total + min(eq_total, room);
        tie_run += eq_total;
        barrier();
    }
}
"#;

/// What the selection with subgroup scans needs: integer scans and sums
/// over the subgroup (exact, so any subgroup size gives the same bits) and
/// the subgroup built-ins. On a device without them the selection of the
/// prefill path keeps its standard kernel.
pub fn select_scan_requires() -> crate::requires::Requires {
    use crate::requires::{Requires, ops};
    Requires {
        subgroup_ops: ops::BASIC | ops::ARITHMETIC,
        ..Requires::NONE
    }
}

/// GLSL of the selection with subgroup scans: the prefill kernel's text
/// with the compaction replaced.
pub fn select_scan_glsl(shape: AttnShape, context: u32) -> Result<String> {
    select_variant_glsl(shape, context, false)
}

/// GLSL of the selection with subgroup scans and, with `sub_hist`, one
/// histogram per subgroup (fewer atomic collisions in the radix rounds; the
/// counts are the same, so the threshold is the same).
pub fn select_variant_glsl(shape: AttnShape, context: u32, sub_hist: bool) -> Result<String> {
    let base = PfAttnKey {
        kernel: PfAttnKernel::Select,
        shape,
        context,
        strict: true,
    }
    .glsl()?;
    let at = base
        .find(SELECT_TAIL_MARK)
        .ok_or_else(|| Error::Plan("selection kernel: compaction not found".into()))?;
    let mut s = base[..at].to_string();
    s.push_str(SELECT_SCAN_TAIL);
    let s = s
        .replacen(
            "#version 450\n",
            "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_arithmetic : require\n",
            1,
        )
        .replacen(
            "shared uint pick[2];",
            "shared uint pick[2];\nshared uint sg_gt[LS];\nshared uint sg_eq[LS];",
            1,
        );
    if !sub_hist {
        return Ok(s);
    }
    let pairs = [
        ("shared uint hist[256];", "shared uint hist[256 * 8];"),
        (
            "for (uint i = lane; i < 256u; i += LS) hist[i] = 0u;",
            "for (uint i = lane; i < 256u * gl_NumSubgroups; i += LS) hist[i] = 0u;",
        ),
        (
            "atomicAdd(hist[(k >> shift) & 255u], 1u);",
            "atomicAdd(hist[gl_SubgroupID * 256u + ((k >> shift) & 255u)], 1u);",
        ),
        (
            "uint c = hist[d];",
            "uint c = 0u; for (uint g_ = 0u; g_ < gl_NumSubgroups; g_++) c += hist[g_ * 256u + d];",
        ),
    ];
    let mut s = s;
    for (a, b) in pairs {
        if !s.contains(a) {
            return Err(Error::Plan(format!("selection kernel: `{a}` not found")));
        }
        s = s.replacen(a, b, 1);
    }
    Ok(s)
}

/// The query-key products of the attention kernel of the prefill path, one
/// head after the other (each lane reads its key once per head).
const CHUNK_QK_OLD: &str = r#"    for (uint h = 0u; h < AH; h++) {
        float l = NEG_BIG;
        if (valid) {
            uint qb = (pc.p[3] + row * QKVS + h * DA) >> 2u;
            PREC vec4 t = vec4(0.0);
            for (uint c = 0u; c < DA / 4u; c++) {
                PREC vec4 p = AWV.v[qb + c] * MRV.v[kb + c];
                t += p;
            }"#;

/// The same products with the loops swapped: each lane reads its key once
/// and adds into one accumulator per head (per head the same products in
/// the same order, so the same bits).
const CHUNK_QK_NEW: &str = r#"    PREC vec4 tq[AH];
    for (uint h = 0u; h < AH; h++) tq[h] = vec4(0.0);
    if (valid) {
        uint qb0 = (pc.p[3] + row * QKVS) >> 2u;
        for (uint c = 0u; c < DA / 4u; c++) {
            vec4 kv = MRV.v[kb + c];
            for (uint h = 0u; h < AH; h++) {
                PREC vec4 p = AWV.v[qb0 + h * (DA / 4u) + c] * kv;
                tq[h] += p;
            }
        }
    }
    for (uint h = 0u; h < AH; h++) {
        float l = NEG_BIG;
        if (valid) {
            PREC vec4 t = tq[h];"#;

/// GLSL of the attention kernel with the key read once per lane.
pub fn chunk_kloop_glsl(shape: AttnShape, context: u32) -> Result<String> {
    let base = PfAttnKey {
        kernel: PfAttnKernel::Chunk,
        shape,
        context,
        strict: true,
    }
    .glsl()?;
    if !base.contains(CHUNK_QK_OLD) {
        return Err(Error::Plan(
            "attention kernel: query-key loop not found".into(),
        ));
    }
    Ok(base.replacen(CHUNK_QK_OLD, CHUNK_QK_NEW, 1))
}

/// Identifier of the selection with subgroup scans.
pub fn select_scan_id(shape: AttnShape, context: u32) -> String {
    let k = PfAttnKey {
        kernel: PfAttnKernel::Select,
        shape,
        context,
        strict: true,
    };
    format!("{}/scan", k.id())
}

/// Stages of the rig.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Stage {
    Score(u32),
    Select,
    SelectScan,
    SelectScanHist,
    Chunk,
    ChunkKloop,
    Sum,
}

impl Stage {
    fn name(&self) -> String {
        match self {
            Stage::Score(0) => "scores".into(),
            Stage::Score(t) => format!("scores-tile{t}"),
            Stage::Select => "select".into(),
            Stage::SelectScan => "select-scan".into(),
            Stage::SelectScanHist => "select-scan-subhist".into(),
            Stage::Chunk => "attention".into(),
            Stage::ChunkKloop => "attention-kloop".into(),
            Stage::Sum => "combine".into(),
        }
    }
}

/// Offsets (words) of the rig's regions.
struct Layout {
    qi: u32,
    om: u32,
    sel: u32,
    q: u32,
    parts: u32,
    out: u32,
    aw_words: u32,
    kv: u32,
    mr_words: u32,
}

impl Layout {
    fn new(shape: &AttnShape, context: u32, rows: u32) -> Layout {
        let k = PfAttnKey {
            kernel: PfAttnKernel::Chunk,
            shape: *shape,
            context,
            strict: true,
        };
        let mut at = 0u32;
        let mut reg = |w: u32| {
            let b = at;
            at += w.next_multiple_of(4);
            b
        };
        let qi = reg(rows * shape.idx_heads * shape.idx_dim);
        let om = reg(rows * 8);
        let sel = reg(rows * shape.topk);
        let q = reg(rows * k.qkv_stride());
        let parts = reg(rows * k.chunks() * k.part_words());
        let out = reg(rows * shape.heads * shape.head_dim);
        let kv = (context * shape.idx_dim).next_multiple_of(4);
        Layout {
            qi,
            om,
            sel,
            q,
            parts,
            out,
            aw_words: at,
            kv,
            mr_words: kv + context * 2 * shape.head_dim,
        }
    }
}

/// What one stage measured.
#[derive(Debug, Clone)]
pub struct StageTime {
    /// Stage name.
    pub name: String,
    /// Median seconds over the rounds.
    pub seconds: f64,
    /// Longest submission.
    pub longest_s: f64,
}

/// Runs the attention of `rows` query rows at the end of a context of
/// `context` positions stage by stage. Returns the times and whether the
/// selection variants and the score tiles agree with the prefill kernels
/// bit for bit.
pub fn attention_stages(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: AttnShape,
    context: u32,
    rows: u32,
    tiles: &[u32],
    rounds: usize,
) -> Result<Value> {
    if rows == 0 || context < rows || context <= shape.topk {
        return Err(Error::Plan(
            "attention rig: context must exceed top-k and rows".into(),
        ));
    }
    let lay = Layout::new(&shape, context, rows);
    let key = |kernel| PfAttnKey {
        kernel,
        shape,
        context,
        strict: true,
    };
    let pipe = |gpu: &mut Gpu, kernels: &mut Kernels, st: Stage| -> Result<PipelineId> {
        let (id, glsl) = match st {
            Stage::Score(0) => (
                key(PfAttnKernel::Score).id(),
                key(PfAttnKernel::Score).glsl()?,
            ),
            Stage::Score(t) => (
                key(PfAttnKernel::ScoreTiled(t)).id(),
                key(PfAttnKernel::ScoreTiled(t)).glsl()?,
            ),
            Stage::Select => (
                key(PfAttnKernel::Select).id(),
                key(PfAttnKernel::Select).glsl()?,
            ),
            Stage::SelectScan => (
                select_scan_id(shape, context),
                select_scan_glsl(shape, context)?,
            ),
            Stage::SelectScanHist => (
                format!("{}-subhist", select_scan_id(shape, context)),
                select_variant_glsl(shape, context, true)?,
            ),
            Stage::ChunkKloop => (
                format!("{}/kloop", key(PfAttnKernel::Chunk).id()),
                chunk_kloop_glsl(shape, context)?,
            ),
            Stage::Chunk => (
                key(PfAttnKernel::Chunk).id(),
                key(PfAttnKernel::Chunk).glsl()?,
            ),
            Stage::Sum => (key(PfAttnKernel::Sum).id(), key(PfAttnKernel::Sum).glsl()?),
        };
        let spirv = kernels.compiler.spirv(&glsl)?;
        gpu.pipeline(&id, &spirv)
            .map_err(|e| Error::Plan(format!("{}: {e}", st.name())))
    };
    let aw = gpu.create_buffer(u64::from(lay.aw_words) * 4)?;
    let mr = gpu.create_buffer(u64::from(lay.mr_words) * 4)?;
    let sc = gpu.create_buffer(u64::from(rows) * u64::from(context) * 4)?;
    let params = gpu.create_buffer(64)?;
    let bufs: [BufferId; 5] = [params, aw, mr, params, sc];
    let result = (|| -> Result<Value> {
        let rv = crate::synth::random_vec;
        gpu.write_f32(
            aw,
            u64::from(lay.qi),
            &rv((rows * shape.idx_heads * shape.idx_dim) as usize, 1.0, 71),
        )?;
        let w: Vec<f32> = (0..rows * 8).map(|i| 0.1 + (i % 7) as f32 * 0.03).collect();
        gpu.write_f32(aw, u64::from(lay.om), &w)?;
        let k = key(PfAttnKernel::Chunk);
        gpu.write_f32(
            aw,
            u64::from(lay.q),
            &rv((rows * k.qkv_stride()) as usize, 1.0, 72),
        )?;
        gpu.write_f32(mr, 0, &rv((context * shape.idx_dim) as usize, 1.0, 73))?;
        gpu.write_f32(
            mr,
            u64::from(lay.kv),
            &rv((context * 2 * shape.head_dim) as usize, 1.0, 74),
        )?;
        let mut pc = [0u32; PC_WORDS];
        pc[3] = lay.q;
        pc[4] = lay.qi;
        pc[5] = context - rows;
        pc[6] = lay.kv;
        pc[7] = lay.om;
        pc[9] = 0;
        pc[10] = lay.sel;
        pc[11] = lay.parts;
        pc[12] = lay.out;
        let mut out = Vec::new();
        let run = |gpu: &mut Gpu, kernels: &mut Kernels, st: Stage| -> Result<StageTime> {
            let p = pipe(gpu, kernels, st)?;
            let (x, units) = match st {
                Stage::Score(0) => (context.div_ceil(64), rows),
                Stage::Score(t) => (context.div_ceil(LS_SCORE_TILED), rows.div_ceil(t)),
                Stage::Select | Stage::SelectScan | Stage::SelectScanHist => (1, rows),
                Stage::Chunk | Stage::ChunkKloop => (k.chunks(), rows),
                Stage::Sum => ((shape.heads * shape.head_dim / 4).div_ceil(64), rows),
            };
            // Estimates per unit (a row or a tile): with every unit running
            // alone a submission still stays below a tenth of a second.
            let per_unit = match st {
                Stage::Score(t) => 1e-5 * f64::from(t.max(1)) * f64::from(context) / 8192.0,
                Stage::Select | Stage::SelectScan | Stage::SelectScanHist => {
                    1e-5 * f64::from(context) / 8192.0
                }
                Stage::Chunk | Stage::ChunkKloop => 2e-3,
                Stage::Sum => 2e-4,
            };
            let piece = Piece {
                cut: Cut::Units,
                ..Piece::plain(
                    work(st.name(), p, bufs, pc, x, units, per_unit, true),
                    Live::Fixed(units),
                )
            };
            let planned = plan(
                &[Group {
                    label: st.name(),
                    pieces: vec![piece],
                }],
                rows,
                gpu.config().budget_s * 0.5,
                1e-5,
            )?;
            let rec = Recorded::record(gpu, planned, 1e-5)?;
            let mut times = Vec::new();
            let mut longest = 0f64;
            let r = (|| -> Result<()> {
                for i in 0..=rounds {
                    let s = rec.run(gpu, rows, &mut no_hook)?;
                    longest = longest.max(s.longest_s);
                    if i > 0 {
                        times.push(s.seconds.iter().sum::<f64>());
                    }
                }
                Ok(())
            })();
            rec.free(gpu);
            r?;
            times.sort_by(f64::total_cmp);
            Ok(StageTime {
                name: st.name(),
                seconds: times[times.len() / 2],
                longest_s: longest,
            })
        };
        // Scores: untiled first (the reference), then the tiles.
        let mut tiles_equal = Vec::new();
        out.push(run(gpu, kernels, Stage::Score(0))?);
        let reference = gpu.read_f32(sc, 0, (rows * context) as usize)?;
        for &t in tiles {
            out.push(run(gpu, kernels, Stage::Score(t))?);
            let got = gpu.read_f32(sc, 0, (rows * context) as usize)?;
            let same = got
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            tiles_equal.push(json!({"tile": t, "equal": same}));
        }
        // Selection: the prefill kernel, then the scan variant; same lists.
        out.push(run(gpu, kernels, Stage::Select)?);
        let sel_ref = gpu.read_u32(aw, u64::from(lay.sel), (rows * shape.topk) as usize)?;
        gpu.write_u32(
            aw,
            u64::from(lay.sel),
            &vec![u32::MAX; (rows * shape.topk) as usize],
        )?;
        out.push(run(gpu, kernels, Stage::SelectScan)?);
        let sel_scan = gpu.read_u32(aw, u64::from(lay.sel), (rows * shape.topk) as usize)?;
        gpu.write_u32(
            aw,
            u64::from(lay.sel),
            &vec![u32::MAX; (rows * shape.topk) as usize],
        )?;
        out.push(run(gpu, kernels, Stage::SelectScanHist)?);
        let sel_hist = gpu.read_u32(aw, u64::from(lay.sel), (rows * shape.topk) as usize)?;
        let select_equal = sel_ref == sel_scan;
        let select_hist_equal = sel_ref == sel_hist;
        let parts_words = (rows * k.chunks() * k.part_words()) as usize;
        out.push(run(gpu, kernels, Stage::Chunk)?);
        let parts_ref = gpu.read_f32(aw, u64::from(lay.parts), parts_words)?;
        gpu.write_f32(aw, u64::from(lay.parts), &vec![f32::NAN; parts_words])?;
        out.push(run(gpu, kernels, Stage::ChunkKloop)?);
        let parts_new = gpu.read_f32(aw, u64::from(lay.parts), parts_words)?;
        let chunk_equal = parts_ref
            .iter()
            .zip(&parts_new)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        out.push(run(gpu, kernels, Stage::Sum)?);
        let kv_bytes_per_row = u64::from(shape.topk) * u64::from(2 * shape.head_dim) * 4;
        Ok(json!({
            "context": context,
            "rows": rows,
            "stages": out.iter().map(|t| json!({
                "stage": t.name, "seconds": t.seconds, "per_row_us": t.seconds / f64::from(rows) * 1e6,
                "longest_submission_s": t.longest_s,
            })).collect::<Vec<_>>(),
            "score_tiles_equal_untiled": tiles_equal,
            "select_scan_equal_select": select_equal,
            "select_subhist_equal_select": select_hist_equal,
            "attention_kloop_equal_attention": chunk_equal,
            "lower_bounds_per_row": {
                "indexer_key_bytes_untiled": u64::from(context) * u64::from(shape.idx_dim) * 4,
                "indexer_flop": 2 * u64::from(context) * u64::from(shape.idx_heads * shape.idx_dim),
                "selected_kv_bytes": kv_bytes_per_row,
                "attention_flop": 4 * u64::from(shape.topk) * u64::from(shape.heads * shape.head_dim),
            },
        }))
    })();
    for b in [aw, mr, sc, params] {
        gpu.destroy_buffer(b);
    }
    result
}

#[cfg(test)]
mod requires_tests {
    use super::*;

    #[test]
    fn the_scan_and_the_key_loop_declare_what_their_sources_need() {
        let shape = AttnShape::NANO;
        for context in [4096, 24576] {
            let select = crate::requires::scan_glsl(&select_scan_glsl(shape, context).unwrap());
            assert!(select.within(select_scan_requires()), "{select:?}");
            let chunk = crate::requires::scan_glsl(&chunk_kloop_glsl(shape, context).unwrap());
            assert_eq!(chunk, crate::requires::Requires::NONE, "{chunk:?}");
        }
    }
}
