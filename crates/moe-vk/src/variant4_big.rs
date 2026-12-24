//! Fourth-round measurement helpers for the parts of a pass that have their
//! own modules: the attention sublayer (without indexer selection at short
//! context) and the output head, in the weight formats of the packed tiers;
//! and pipelines with a required subgroup size (32-lane waves, an
//! experiment for the row stages that are bound by arithmetic).
//!
//! Attention and head run through the production modules
//! ([`crate::attn::AttnOp`], [`crate::head::Head`]): the same programs the
//! model records, on synthetic weights in the model's shape. Their buffer
//! indices are the modules' own (checked by their tests); this module adds
//! no kernel.

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::attn::{AttnOp, AttnShape, AttnSpec, AttnWeights, MatRef, RMAX};
use crate::device::{BufferId, Gpu, PipelineId, RunMode};
use crate::error::{Error, Result};
use crate::head::{Head, HeadMethod, HeadSpec, SampleSpec};
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::kernels::{CostModel, Kernels};
use crate::kvstore::{KvStore, StoreExport, StorePrecision, StoreRow, StoreShape};
use crate::pack::PackedMatrix;
use crate::synth::{random_matrix, random_vec};
use crate::variant::rig::KernelSrc;
use std::collections::HashMap;

/// Pipelines by identifier and wave width (`None`: the driver's choice).
#[derive(Debug, Default)]
pub struct WavePipelines {
    ids: HashMap<(String, Option<u32>), PipelineId>,
}

impl WavePipelines {
    /// The pipeline of `k` with an optional required subgroup size.
    pub fn get(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        k: &KernelSrc,
        wave: Option<u32>,
    ) -> Result<PipelineId> {
        let key = (k.id.clone(), wave);
        if let Some(p) = self.ids.get(&key) {
            return Ok(*p);
        }
        let spirv = kernels.compiler.spirv(&k.glsl)?;
        let p = match wave {
            None => gpu.pipeline(&k.id, &spirv)?,
            Some(w) => gpu.pipeline_with_subgroup_size(&format!("{}/wave{w}", k.id), &spirv, w)?,
        };
        self.ids.insert(key, p);
        Ok(p)
    }
}

/// A chain of `n` rows of conversation 1.
pub fn chain(n: usize) -> Vec<StoreRow> {
    (0..n)
        .map(|j| StoreRow {
            conversation: 1,
            parent: if j == 0 { None } else { Some(j as u32 - 1) },
        })
        .collect()
}

/// Weight formats of an attention layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttnFormats {
    /// `[wq; wk; wv]` and `wo`.
    pub main: WeightFormat,
    /// Indexer matrices.
    pub indexer: WeightFormat,
}

/// Synthetic attention weights in the model's shape and the given formats.
pub fn attention_weights(shape: &AttnShape, f: AttnFormats, seed: u64) -> AttnWeights {
    let s = shape;
    let mut norms = Vec::new();
    for (i, n) in [s.dim, s.dim, s.idx_dim, s.idx_dim].into_iter().enumerate() {
        let v = random_vec(n as usize, 0.5, seed + 10 + i as u64);
        norms.extend(v.iter().map(|x| if i % 2 == 0 { 1.0 + x } else { *x }));
    }
    AttnWeights {
        qkv: random_matrix(f.main, (s.heads + 2) * s.head_dim, s.dim, seed),
        idx_kw: random_matrix(f.indexer, s.idx_dim + s.idx_heads, s.dim, seed + 1),
        idx_q: random_matrix(f.indexer, s.idx_heads * s.idx_dim, s.dim, seed + 2),
        wo: random_matrix(f.main, s.dim, s.heads * s.head_dim, seed + 3),
        norms,
    }
}

/// An attention sublayer ready to run: weights, a store holding `context`
/// earlier tokens, one operation per row stage.
pub struct AttnBench {
    arena: Arena,
    store: KvStore,
    ops: Vec<(u32, AttnOp)>,
    x: BufferId,
    y: BufferId,
    /// Bytes of the weights a pass reads (the projections; the indexer
    /// matrices are only read at long context).
    pub weight_bytes: u64,
    /// Bytes the bench allocated on the device (arena, store, buffers).
    pub device_bytes: u64,
}

impl AttnBench {
    /// Builds the sublayer for the row stages `stages`.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        cost: &CostModel,
        formats: AttnFormats,
        context: u32,
        stages: &[u32],
    ) -> Result<AttnBench> {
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
                precision: StorePrecision::F32,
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
        let mut ops = Vec::new();
        for &stage in stages {
            ops.push((
                stage,
                AttnOp::new(
                    gpu,
                    kernels,
                    &arena,
                    &store,
                    AttnSpec {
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
                    },
                    cost,
                )?,
            ));
        }
        let device_bytes = weight_bytes
            + w.idx_kw.words.len() as u64 * 4
            + w.idx_q.words.len() as u64 * 4
            + 2 * u64::from(max_context) * u64::from(shape.head_dim + shape.idx_dim) * 4;
        Ok(AttnBench {
            arena,
            store,
            ops,
            x,
            y,
            weight_bytes,
            device_bytes,
        })
    }

    /// One pass of `live` rows on the smallest stage that holds them:
    /// (seconds of the pass, submissions, dispatches).
    pub fn run(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        live: u32,
    ) -> Result<(f64, u32, u32)> {
        let (_, op) = self
            .ops
            .iter_mut()
            .find(|(s, _)| *s >= live)
            .ok_or_else(|| Error::Range(format!("attention bench: no stage for {live} rows")))?;
        let pass = op.run(
            gpu,
            kernels,
            &self.arena,
            &mut self.store,
            &chain(live as usize),
            RunMode::Measured,
        )?;
        Ok((
            pass.stats.total_s,
            pass.stats.submissions,
            pass.stats.dispatches,
        ))
    }

    /// Releases everything.
    pub fn free(self, gpu: &mut Gpu) {
        for (_, op) in self.ops {
            op.free(gpu);
        }
        self.store.free(gpu);
        self.arena.free(gpu);
        gpu.destroy_buffer(self.x);
        gpu.destroy_buffer(self.y);
    }
}

/// The output head in a packed format: one matrix of `vocab` rows (a block
/// of distinct random rows repeated, which costs the same to read), heads
/// for several row stages and for prefixes of the vocabulary (the size
/// ladder).
pub struct HeadBench {
    arena: Arena,
    heads: Vec<(u32, u32, Head)>,
    mats: Vec<MatRef>,
    x: BufferId,
    /// Bytes of the full matrix.
    pub matrix_bytes: u64,
}

impl HeadBench {
    /// Builds the head: `vocab` rows of `dim` in `format`, heads for every
    /// stage of `stages` with the full vocabulary, and stage-1 heads for the
    /// vocabulary prefixes in `ladder` (each in a placement of its own).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        cost: &CostModel,
        format: WeightFormat,
        vocab: u32,
        dim: u32,
        stages: &[u32],
        ladder: &[u32],
        upload: bool,
    ) -> Result<HeadBench> {
        let block_rows = 16_384u32.min(vocab);
        if !vocab.is_multiple_of(block_rows) {
            return Err(Error::Range(
                "head bench: vocabulary a multiple of 16384".into(),
            ));
        }
        let block = random_matrix(format, block_rows, dim, 0x4EAD);
        let shell = PackedMatrix {
            format,
            rows: vocab,
            cols: dim,
            words: Vec::new(),
        };
        let mut plan = ArenaPlan::for_device(gpu.caps())?;
        let e = MatRef::place(&mut plan, "head", &shell)?;
        // The ladder heads need placements of their own size: the first
        // `v` rows of the same matrix.
        let mut lads = Vec::new();
        for &v in ladder {
            let v = v.min(vocab);
            let sm = PackedMatrix {
                rows: v,
                ..shell.clone()
            };
            lads.push((v, MatRef::place(&mut plan, &format!("head.l{v}"), &sm)?));
        }
        let mut arena = Arena::create(gpu, plan)?;
        let matrix_bytes = u64::from(vocab) * shell.row_bytes();
        if upload {
            let bytes = block.bytes().repeat((vocab / block_rows) as usize);
            arena.upload(gpu, kernels, e.placement, &bytes, UploadMode::GpuCopy)?;
            let row_bytes = shell.row_bytes() as usize;
            for (v, m) in &lads {
                arena.upload(
                    gpu,
                    kernels,
                    m.placement,
                    &bytes[..*v as usize * row_bytes],
                    UploadMode::GpuCopy,
                )?;
            }
        }
        let x = gpu.create_buffer(8 * u64::from(dim) * 4)?;
        gpu.write_f32(x, 0, &random_vec(8 * dim as usize, 1.0, 8))?;
        let mut heads = Vec::new();
        let mut make = |gpu: &mut Gpu, m: MatRef, stage: u32| -> Result<Head> {
            Head::new(
                gpu,
                kernels,
                &arena,
                HeadSpec {
                    exact: m,
                    lowres: None,
                    eps: Vec::new(),
                    stage,
                    cap: 2048,
                    strict: true,
                    x,
                    x_base: 0,
                    screen: None,
                    rank: false,
                },
                cost,
            )
        };
        for (v, m) in &lads {
            heads.push((*v, 1, make(gpu, *m, 1)?));
        }
        for &s in stages {
            heads.push((vocab, s, make(gpu, e, s)?));
        }
        let mut mats = vec![e];
        mats.extend(lads.iter().map(|(_, m)| *m));
        Ok(HeadBench {
            arena,
            heads,
            mats,
            x,
            matrix_bytes,
        })
    }

    /// The device buffers holding the matrices (to read them once before the
    /// first measurement).
    pub fn buffers(&self) -> Vec<BufferId> {
        let mut out: Vec<BufferId> = Vec::new();
        for m in &self.mats {
            if let Ok(p) = self.arena.plan().placement(m.placement) {
                for seg in &p.segments {
                    let b = self.arena.buffer(seg.chunk);
                    if !out.contains(&b) {
                        out.push(b);
                    }
                }
            }
        }
        out
    }

    /// One sampling pass with `method` for `live` rows on the head with
    /// `rows` vocabulary rows and the smallest stage that holds them:
    /// (seconds, submissions, dispatches, exact bytes read).
    pub fn run(
        &mut self,
        gpu: &mut Gpu,
        rows: u32,
        live: u32,
        method: HeadMethod,
    ) -> Result<(f64, u32, u32, u64)> {
        let (_, _, head) = self
            .heads
            .iter_mut()
            .filter(|(v, s, _)| *v == rows && *s >= live)
            .min_by_key(|(_, s, _)| *s)
            .ok_or_else(|| Error::Range(format!("head bench: no head for {live} rows")))?;
        let specs: Vec<SampleSpec> = (0..live)
            .map(|j| SampleSpec {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.005,
                seed: 7,
                position: 100 + u64::from(j),
            })
            .collect();
        let list: Vec<u32> = (0..2048u32).map(|i| (i * 127) % rows).collect();
        let (_, pass) = head.sample(gpu, method, &specs, &list, RunMode::Measured)?;
        Ok((
            pass.stats.total_s,
            pass.stats.submissions,
            pass.stats.dispatches,
            pass.exact_bytes,
        ))
    }

    /// Releases everything.
    pub fn free(self, gpu: &mut Gpu) {
        for (_, _, h) in self.heads {
            h.free(gpu);
        }
        self.arena.free(gpu);
        gpu.destroy_buffer(self.x);
    }
}
