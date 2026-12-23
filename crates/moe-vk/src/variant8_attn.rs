//! Attention kernels of the write path with the bits of the standard
//! kernels, and a rig that runs the sublayer with either.
//!
//! * [`chunk_kloop`]: the standard `attn-chunk` computes the logits of a
//!   selected record head by head, so every lane reads the key of its record
//!   once per head. Here the loops are swapped: a lane reads its key once
//!   and adds into one accumulator per head. Per head these are the same
//!   products added in the same order, so the logits, the weights and the
//!   sums keep their bits.
//! * [`gather_wide`]: the standard `attn-gather` gives every lane one
//!   record, which the lane copies four values at a time; a workgroup then
//!   reads 64 places at once, a few bytes of each. Here a workgroup copies
//!   its records one after the other with its lanes across the record, so
//!   every load covers consecutive memory. A copy has no arithmetic.
//!
//! [`AttnFast`] builds the sublayer through the production module
//! ([`crate::attn::AttnOp::build_stages`]) once per choice
//! ([`crate::Kernels::fast`]) and compares outputs and selections.

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::attn::{ATTN_LS, AttnKernel, AttnLayout, AttnOp, AttnShape, AttnSpec, RMAX};
use crate::attn::{AttnPlacement, AttnSources, dense_stages};
use crate::device::{BufferId, Gpu, RunMode};
use crate::error::{Error, Result};
use crate::kernelgen::{RowPlan, header};
use crate::kernels::{CostModel, Kernels};
use crate::kvstore::{KvStore, StoreExport, StorePrecision, StoreShape};
use crate::seq::Program;
use crate::synth::random_vec;
use crate::variant::rig::KernelSrc;
use crate::variant4::big::{AttnFormats, attention_weights, chain};
use crate::variant8::FastChoice;

/// The query-key products of the standard kernel, one head after the other.
const QK_OLD: &str = r#"    for (uint h = 0u; h < AH; h++) {
        float l = NEG_BIG;
        if (valid) {
            uint qb = (P1 + r * P1S + h * DA) >> 2u;
            PREC vec4 t = vec4(0.0);
            for (uint c = 0u; c < DA / 4u; c++) {
                PREC vec4 p = A.a[qb + c] * KVC.v[kb + c];
                t += p;
            }"#;

/// The same products with the loops swapped (the query rows start at a
/// multiple of four words, so the index of head `h` is the first head's plus
/// `h * DA / 4`).
const QK_NEW: &str = r#"    PREC vec4 tq[AH];
    for (uint h = 0u; h < AH; h++) tq[h] = vec4(0.0);
    if (valid) {
        uint qb0 = (P1 + r * P1S) >> 2u;
        for (uint c = 0u; c < DA / 4u; c++) {
            vec4 kq = KVC.v[kb + c];
            for (uint h = 0u; h < AH; h++) {
                PREC vec4 p = A.a[qb0 + h * (DA / 4u) + c] * kq;
                tq[h] += p;
            }
        }
    }
    for (uint h = 0u; h < AH; h++) {
        float l = NEG_BIG;
        if (valid) {
            PREC vec4 t = tq[h];"#;

/// `attn-chunk` with the key read once per lane.
pub fn chunk_kloop(l: &AttnLayout, strict: bool) -> Result<KernelSrc> {
    let id = AttnKernel::Chunk.id(l, strict);
    let base = AttnKernel::Chunk.glsl(l, strict);
    if base.matches(QK_OLD).count() != 1 {
        return Err(Error::Plan(
            "attention kernel: query-key loop not found".into(),
        ));
    }
    let vid = format!("{id}/kloop");
    Ok(KernelSrc {
        glsl: base.replacen(QK_OLD, QK_NEW, 1).replace(&id, &vid),
        id: vid,
    })
}

/// Workgroup = (`RG` selected records, row); the lanes copy one record
/// after the other. Bindings and push constants of the standard gather.
const GATHER_WIDE: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { vec4 v[]; } SRC;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint s[]; } SEL;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;
layout(std430, set = 0, binding = 4) writeonly buffer B4 { vec4 v[]; } KVC;
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint r = FIRST + gl_WorkGroupID.y;
    uint rt = RT + r * 16u;
    uint total = T.t[rt + 4u];
    uint n0 = T.t[rt + 1u];
    bool selecting = T.t[rt + 3u] != 0u;
    uint pages = PG + T.t[rt] * MAXP * 2u;
    for (uint q = 0u; q < RG; q++) {
        uint j = gl_WorkGroupID.x * RG + q;
        if (j >= total) break;
        uint s = selecting ? SEL.s[r * TOPK + j] : j;
        uint src;
        if (s < n0) {
            uint pe = pages + (s >> PSHIFT) * 2u;
            if (T.t[pe] != pc.p[1]) continue;
            src = T.t[pe + 1u] + (s & (PAGE - 1u)) * KVW;
        } else {
            if (pc.p[1] != 0xFFFFFFFFu) continue;
            src = T.t[rt + 8u + (s - n0)] * KVW;
        }
        uint dst = (r * TOPK + j) * KVW;
        for (uint i = lane; i < KVW / 4u; i += LS) KVC.v[(dst >> 2u) + i] = SRC.v[(src >> 2u) + i];
    }
}
"#;

/// `attn-gather` with `records` records per workgroup and the lanes across
/// a record. `None` where it does not apply: stores of packed records (their
/// gather decodes), a count that does not divide the selection.
pub fn gather_wide(l: &AttnLayout, strict: bool, records: u32) -> Option<KernelSrc> {
    if l.store.packed() || records == 0 || !l.shape.topk.is_multiple_of(records) {
        return None;
    }
    let id = format!("{}/wide{records}", AttnKernel::Gather.id(l, strict));
    let mut s = header(ATTN_LS, strict, &id);
    s.push_str(&l.defines());
    s.push_str(&format!("#define RG {records}\n"));
    s.push_str(GATHER_WIDE);
    Some(KernelSrc { id, glsl: s })
}

/// The gather of a choice: workgroups along the selection and the kernel.
pub fn gather_source(l: &AttnLayout, strict: bool, fast: FastChoice) -> (u32, KernelSrc) {
    match gather_wide(l, strict, fast.attn_gather) {
        Some(k) => (l.shape.topk / fast.attn_gather, k),
        None => (
            l.shape.topk / ATTN_LS,
            KernelSrc {
                id: AttnKernel::Gather.id(l, strict),
                glsl: AttnKernel::Gather.glsl(l, strict),
            },
        ),
    }
}

/// The attention kernel of a choice.
pub fn chunk_source(l: &AttnLayout, strict: bool, fast: FastChoice) -> KernelSrc {
    let std = || KernelSrc {
        id: AttnKernel::Chunk.id(l, strict),
        glsl: AttnKernel::Chunk.glsl(l, strict),
    };
    if fast.attn_kloop {
        chunk_kloop(l, strict).unwrap_or_else(|_| std())
    } else {
        std()
    }
}

/// The kernels a choice adds for a layout (for filling a kernel cache).
pub fn kernel_sources(l: &AttnLayout, strict: bool, fast: FastChoice) -> Vec<KernelSrc> {
    let mut out = Vec::new();
    if fast.attn_kloop
        && let Ok(k) = chunk_kloop(l, strict)
    {
        out.push(k);
    }
    if let Some(k) = gather_wide(l, strict, fast.attn_gather) {
        out.push(k);
    }
    out
}

/// The attention sublayer of the model's shape as programs of the module's
/// stages, one per choice of kernels and row stage.
pub struct AttnFast {
    arena: Arena,
    store: KvStore,
    entries: Vec<FastEntry>,
    x: BufferId,
    y: BufferId,
    /// The choices, in the order of [`AttnFast::run`]'s index.
    pub choices: Vec<FastChoice>,
    /// The shape.
    pub shape: AttnShape,
}

struct FastEntry {
    stage: u32,
    op: AttnOp,
    tab: BufferId,
    src: AttnSources,
    progs: Vec<Program>,
}

/// Output of one pass: the attention output of the live rows and their
/// selections.
#[derive(Debug, Clone, PartialEq)]
pub struct FastOut {
    /// Output words of the live rows.
    pub y: Vec<u32>,
    /// Selected positions of the live rows.
    pub selection: Vec<u32>,
    /// Seconds of the pass.
    pub seconds: f64,
    /// Submissions of the pass.
    pub submissions: u32,
    /// Longest submission of the pass in seconds.
    pub longest_s: f64,
}

impl AttnFast {
    /// Builds the sublayer with `context - 1` records in the store and one
    /// program per choice for the row stages 1 to 4. Leaves
    /// [`Kernels::fast`] as it found it.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        shape: AttnShape,
        formats: AttnFormats,
        precision: StorePrecision,
        context: u32,
        choices: &[FastChoice],
    ) -> Result<AttnFast> {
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
        let before = kernels.fast;
        let mut entries = Vec::new();
        let result = (|| -> Result<()> {
            for stage in [1u32, 2, 3, 4] {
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
                let mut progs = Vec::new();
                let mut sources = None;
                for c in choices {
                    kernels.fast = *c;
                    let (mut stages, mut src) =
                        op.build_stages(gpu, kernels, &arena, &store, stage, tab)?;
                    let mut n_src = src.sources as u32;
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
                        &mut n_src,
                        &mut stages,
                    )?;
                    src.dense.extend(wo);
                    src.sources = n_src as usize;
                    progs.push(Program::build(gpu, &stages, cost.seconds_per_dispatch)?);
                    sources = Some(src);
                }
                let src = sources
                    .ok_or_else(|| Error::Plan("attention rig: no choice of kernels".into()))?;
                entries.push(FastEntry {
                    stage,
                    op,
                    tab,
                    src,
                    progs,
                });
            }
            Ok(())
        })();
        kernels.fast = before;
        result?;
        Ok(AttnFast {
            arena,
            store,
            entries,
            x,
            y,
            choices: choices.to_vec(),
            shape,
        })
    }

    /// One pass of `live` rows (1 to 4) with the program of choice `which`.
    pub fn run(&mut self, gpu: &mut Gpu, live: u32, which: usize) -> Result<FastOut> {
        let e = self
            .entries
            .iter()
            .find(|e| e.stage == live)
            .ok_or_else(|| Error::Range(format!("attention rig: no stage for {live} rows")))?;
        let prog = e
            .progs
            .get(which)
            .ok_or_else(|| Error::Range(format!("attention rig: no choice {which}")))?;
        let rows = chain(live as usize);
        let prep = e.op.prepare(gpu, &mut self.store, &rows, &e.src, e.tab)?;
        let d = self.shape.dim;
        gpu.write_u32(self.y, 0, &vec![0x7FC0_0000; (live * d) as usize])?;
        let stats = prog.run(gpu, &prep.counts, live, RunMode::Measured)?;
        let y = gpu.read_u32(self.y, 0, (live * d) as usize)?;
        let pass = self.store.plan_pass(&rows)?.clone();
        let mut selection = Vec::new();
        for (r, row) in pass.rows.iter().enumerate() {
            selection.extend(e.op.read_selection(gpu, r as u32, row.context())?);
        }
        Ok(FastOut {
            y,
            selection,
            seconds: stats.total_s,
            submissions: stats.submissions,
            longest_s: stats.longest_s,
        })
    }

    /// The layout of the sublayer (for the kernels of a choice).
    pub fn layout(&self) -> Option<AttnLayout> {
        self.entries.first().map(|e| *e.op.layout())
    }

    /// Releases everything.
    pub fn free(self, gpu: &mut Gpu) {
        for e in self.entries {
            for p in e.progs {
                p.free(gpu);
            }
            gpu.destroy_buffer(e.tab);
            e.op.free(gpu);
        }
        self.store.free(gpu);
        self.arena.free(gpu);
        gpu.destroy_buffer(self.x);
        gpu.destroy_buffer(self.y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> AttnLayout {
        AttnLayout {
            shape: AttnShape::NANO,
            page: 256,
            max_pages: 80,
            stage: 4,
            store: StorePrecision::F32,
        }
    }

    #[test]
    fn the_kernels_generate_and_use_no_subgroup_operation() {
        let l = layout();
        let k = chunk_kloop(&l, true).unwrap();
        assert!(k.id.ends_with("/kloop"));
        assert!(k.glsl.contains("tq[h] += p;"));
        assert!(!k.glsl.contains(QK_OLD));
        assert_eq!(
            crate::requires::scan_glsl(&k.glsl),
            crate::requires::Requires::NONE
        );
        for g in crate::variant8::GATHER_GROUPS {
            let w = gather_wide(&l, true, g).unwrap();
            assert!(w.glsl.contains(&format!("#define RG {g}\n")));
            assert_eq!(
                crate::requires::scan_glsl(&w.glsl),
                crate::requires::Requires::NONE
            );
            let (groups, _) = gather_source(
                &l,
                true,
                FastChoice {
                    attn_gather: g,
                    ..FastChoice::default()
                },
            );
            assert_eq!(groups * g, l.shape.topk);
        }
        // Stores of FP8 records and the default keep the standard gather.
        assert!(
            gather_wide(
                &AttnLayout {
                    store: StorePrecision::Fp8,
                    ..l
                },
                true,
                8
            )
            .is_none()
        );
        let (groups, k) = gather_source(&l, true, FastChoice::default());
        assert_eq!(groups, l.shape.topk / ATTN_LS);
        assert_eq!(k.id, AttnKernel::Gather.id(&l, true));
        assert_eq!(
            chunk_source(&l, true, FastChoice::default()).glsl,
            AttnKernel::Chunk.glsl(&l, true)
        );
    }
}
