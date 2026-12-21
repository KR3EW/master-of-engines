//! The convolution of the GDP input projections over the rows of a chunk:
//! a rig that runs a convolution kernel on given inputs, checks its buffer
//! ranges on the host, compares it with the scalar twin and times it.
//!
//! The convolution of row `n` and channel `ch` is
//! `silu(Σ_{j<K-1} tap[j] · x[n-K+1+j] + tap[K-1] · x[n])` over the raw
//! projections `x` of the channel (the window of the state supplies the rows
//! before the chunk). It is not recurrent: an output depends on the raw
//! inputs of `K` rows only, never on an earlier output. The kernel of the
//! prefill path ([`super::kern::PfKey::Conv`]) still walks the rows one
//! after the other, one lane per channel, because it writes its outputs in
//! place over the raw inputs and keeps the last `K - 1` raw values in
//! registers.
//!
//! # Row-parallel kernels
//!
//! [`ConvKernel::Par`] computes the same sums in the same order, but one
//! thread per channel and block of [`ConvParPlan::block`] rows, all blocks
//! at once. Writing in place is what keeps the blocks from simply reading
//! the `K - 1` raw rows before them (the block before may already have
//! overwritten them), so two dispatches run:
//!
//! 1. [`ConvParKey`] with `edge`: copies the window of the state (block 0)
//!    and the last `K - 1` raw rows before every other block into an edge
//!    region, `[block][K - 1][C]`.
//! 2. [`ConvParKey`] without `edge`: every thread loads its block's raw
//!    rows into registers, takes the rows before them from the edge region,
//!    and writes `silu(conv)` over its rows, the snapshot windows of its
//!    rows and, in the block of the last row, the window of the state.
//!
//! Both are cut along their units (blocks), not along the rows. Push
//! constants: p1 projection base, p2 stride, p3 taps base, p4 source slot
//! base, p5 destination slot base, p6 snapshot table, p7 window offset of
//! the layer, p8 edge region base (binding 3), p11 rows of the chunk.

use crate::device::{BufferId, Cmd, Gpu, GridSrc, PC_WORDS};
use crate::error::{Error, Result};
use crate::kernelgen::{def, header};
use crate::kernels::Kernels;
use crate::mathfn;
use crate::variant::rig::{Dispatch, Ledger, Span, check_spans};
use moe_twin::trunk::GdpShape;

use super::kern::PfKey;
use super::ops::pipeline;

/// Plan of the row-parallel convolution. Changes no bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvParPlan {
    /// Rows per thread (at least `K - 1`, at most 64).
    pub block: u32,
    /// Channels (lanes) per workgroup: 32, 64, 128 or 256.
    pub lanes: u32,
}

impl ConvParPlan {
    /// The plan tried first by the tests (a fast row-parallel plan on the
    /// development machine and on the target device, where neither beats
    /// the row kernel; the device run measures all of them).
    pub const DEFAULT: ConvParPlan = ConvParPlan {
        block: 32,
        lanes: 64,
    };

    /// Blocks of a chunk of `rows` rows.
    pub fn blocks(&self, rows: u32) -> u32 {
        rows.div_ceil(self.block.max(1)).max(1)
    }

    /// Words of the edge region for `rows` rows.
    pub fn edge_words(&self, shape: &GdpShape, rows: u32) -> u64 {
        u64::from(self.blocks(rows)) * u64::from(shape.taps - 1) * u64::from(shape.channels())
    }

    /// Checks the plan against a shape.
    pub fn check(&self, shape: &GdpShape) -> Result<()> {
        if self.block < shape.taps.saturating_sub(1).max(1)
            || self.block > 64
            || !matches!(self.lanes, 32 | 64 | 128 | 256)
        {
            return Err(Error::Plan(format!(
                "row-parallel convolution: plan {self:?} does not fit {} taps",
                shape.taps
            )));
        }
        Ok(())
    }

    /// Short name.
    pub fn name(&self) -> String {
        format!("b{}-l{}", self.block, self.lanes)
    }

    /// The plans the device run compares.
    pub fn candidates() -> Vec<ConvParPlan> {
        let mut v = Vec::new();
        for block in [4, 8, 16, 32, 64] {
            for lanes in [64, 256] {
                v.push(ConvParPlan { block, lanes });
            }
        }
        v
    }
}

/// One of the two kernels of the row-parallel convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvParKey {
    /// Channels `C`.
    pub channels: u32,
    /// Taps `K`.
    pub taps: u32,
    /// Plan.
    pub plan: ConvParPlan,
    /// The edge copy (otherwise the convolution).
    pub edge: bool,
}

impl ConvParKey {
    /// Unique text form: the cache key.
    pub fn id(&self) -> String {
        format!(
            "pf-conv-{}/c{}-k{}/{}",
            if self.edge { "edge" } else { "par" },
            self.channels,
            self.taps,
            self.plan.name()
        )
    }

    /// Lanes per workgroup.
    pub fn local_size(&self) -> u32 {
        self.plan.lanes
    }

    /// Workgroups along x (channel groups).
    pub fn x_groups(&self) -> u32 {
        self.channels.div_ceil(self.plan.lanes)
    }

    /// Generates the GLSL source.
    pub fn glsl(&self) -> Result<String> {
        if self.channels == 0 || self.taps < 2 || self.taps > 8 {
            return Err(Error::Plan("row-parallel convolution: bad shape".into()));
        }
        if self.plan.block < self.taps - 1
            || self.plan.block > 64
            || !matches!(self.plan.lanes, 32 | 64 | 128 | 256)
        {
            return Err(Error::Plan(format!(
                "row-parallel convolution: plan {:?} does not fit",
                self.plan
            )));
        }
        let mut s = header(self.plan.lanes, true, &self.id());
        def(&mut s, "CONV_CH", self.channels);
        def(&mut s, "KTAPS", self.taps);
        def(&mut s, "BLOCK", self.plan.block);
        if self.edge {
            s.push_str(EDGE_BODY);
        } else {
            s.push_str(&mathfn::glsl());
            s.push_str(PAR_BODY);
        }
        Ok(s)
    }
}

/// Edge copy (see the module documentation).
const EDGE_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float s[]; } S;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
void main() {
    uint ch = gl_WorkGroupID.x * LS + gl_LocalInvocationID.x;
    uint b = FIRST + gl_WorkGroupID.y + pc.p[15];
    if (ch >= CONV_CH) return;
    uint e = pc.p[8] + b * (KTAPS - 1u) * CONV_CH + ch;
    if (b == 0u) {
        uint w = pc.p[4] + pc.p[7] + ch * (KTAPS - 1u);
        for (uint j = 0u; j + 1u < KTAPS; j++) F.f[e + j * CONV_CH] = S.s[w + j];
    } else {
        uint r0 = b * BLOCK - (KTAPS - 1u);
        for (uint j = 0u; j + 1u < KTAPS; j++) {
            F.f[e + j * CONV_CH] = F.f[pc.p[1] + (r0 + j) * pc.p[2] + ch];
        }
    }
}
"#;

/// Row-parallel convolution (see the module documentation): the
/// operations of the row kernel in the same order.
const PAR_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { float s[]; } S;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

void main() {
    uint ch = gl_WorkGroupID.x * LS + gl_LocalInvocationID.x;
    uint b = FIRST + gl_WorkGroupID.y + pc.p[15];
    if (ch >= CONV_CH) return;
    uint rows = pc.p[11];
    uint n0 = b * BLOCK;
    float x[BLOCK];
    // Rows past the chunk read its last row (never used): every load stays
    // inside the rows of the chunk.
    for (uint i = 0u; i < BLOCK; i++) x[i] = F.f[pc.p[1] + min(n0 + i, rows - 1u) * pc.p[2] + ch];
    float tap[KTAPS];
    for (uint j = 0u; j < KTAPS; j++) tap[j] = PF(pc.p[3] + ch * KTAPS + j);
    float hist[KTAPS - 1];
    uint e = pc.p[8] + b * (KTAPS - 1u) * CONV_CH + ch;
    for (uint j = 0u; j + 1u < KTAPS; j++) hist[j] = F.f[e + j * CONV_CH];
    uint snaps = P.p[pc.p[6]];
    for (uint i = 0u; i < BLOCK; i++) {
        uint n = n0 + i;
        if (n >= rows) break;
        float raw = x[i];
        PREC float sum = 0.0;
        for (uint j = 0u; j + 1u < KTAPS; j++) {
            PREC float t = tap[j] * hist[j];
            sum += t;
        }
        PREC float tl = tap[KTAPS - 1u] * raw;
        sum += tl;
        F.f[pc.p[1] + n * pc.p[2] + ch] = det_silu(sum);
        for (uint j = 0u; j + 2u < KTAPS; j++) hist[j] = hist[j + 1u];
        hist[KTAPS - 2u] = raw;
        for (uint q = 0u; q < snaps; q++) {
            if (P.p[pc.p[6] + 1u + 2u * q] == n) {
                uint sb = P.p[pc.p[6] + 2u + 2u * q] + pc.p[7] + ch * (KTAPS - 1u);
                for (uint j = 0u; j + 1u < KTAPS; j++) S.s[sb + j] = hist[j];
            }
        }
        if (n + 1u == rows) {
            uint wd = pc.p[5] + pc.p[7] + ch * (KTAPS - 1u);
            for (uint j = 0u; j + 1u < KTAPS; j++) S.s[wd + j] = hist[j];
        }
    }
}
"#;

/// Which kernel computes the convolution of a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConvKernel {
    /// The kernel of the prefill path: one lane per channel, the rows one
    /// after the other.
    Rows,
    /// Row-parallel: edge copy, then one thread per channel and block.
    Par(ConvParPlan),
    /// Fused with the preparation of keys and query (see
    /// [`super::gdpfuse`]); only together with a plan of the sequential
    /// kernel that expects packed keys ([`super::gdpfuse::paired`]).
    Fused(super::gdpfuse::FusePlan),
    /// The kernel of the device's profile for the chunk size (see
    /// [`super::gdpseq::PROFILES`]), otherwise [`ConvKernel::Rows`].
    Auto,
}

impl ConvKernel {
    /// Short name for reports.
    pub fn name(&self) -> String {
        match self {
            ConvKernel::Rows => "conv-rows".into(),
            ConvKernel::Par(p) => format!("conv-par-{}", p.name()),
            ConvKernel::Fused(p) => format!("conv-fused-{}", p.name()),
            ConvKernel::Auto => "conv-auto".into(),
        }
    }

    /// The kernel for a chunk of `rows` rows on the device `caps`.
    pub fn resolve(self, caps: &crate::device::Capabilities, rows: u32) -> ConvKernel {
        match self {
            ConvKernel::Auto => super::gdpseq::profile(caps)
                .and_then(|p| super::gdpseq::pick(p.conv, rows))
                .filter(|k| *k != ConvKernel::Auto)
                .unwrap_or(ConvKernel::Rows),
            k => k,
        }
    }
}

/// Inputs of the convolution of one layer over a chunk.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvCase {
    /// Shape.
    pub shape: GdpShape,
    /// Rows of the chunk.
    pub rows: u32,
    /// Raw projections, `rows` rows of [`ConvCase::stride`] words (only the
    /// first `C` of a row are read and written).
    pub proj: Vec<f32>,
    /// Window before the chunk, `[K - 1, C]`, oldest first.
    pub window: Vec<f32>,
    /// Taps `[C, K]`, oldest first.
    pub taps: Vec<f32>,
    /// Snapshots after these rows (0-based).
    pub snapshots: Vec<u32>,
}

impl ConvCase {
    /// Words per projection row.
    pub fn stride(shape: &GdpShape) -> u32 {
        shape.proj_rows().next_multiple_of(4)
    }

    /// Random inputs (deterministic in `seed`).
    pub fn random(shape: GdpShape, rows: u32, seed: u64, snapshots: &[u32]) -> ConvCase {
        let c = shape.channels() as usize;
        let k = shape.taps as usize;
        let stride = Self::stride(&shape) as usize;
        ConvCase {
            shape,
            rows,
            proj: crate::synth::random_vec(rows as usize * stride, 1.0, seed),
            window: crate::synth::random_vec((k - 1) * c, 1.0, seed + 1),
            taps: crate::synth::random_vec(c * k, 0.5, seed + 2),
            snapshots: snapshots.to_vec(),
        }
    }
}

/// What [`run_conv_in`] returns.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvRun {
    /// Outputs, `rows` rows of `C`.
    pub out: Vec<f32>,
    /// Window after the last row, `[K - 1, C]`.
    pub window: Vec<f32>,
    /// Window after every snapshot row.
    pub snaps: Vec<Vec<f32>>,
    /// Median seconds of the whole convolution (sum of its submissions).
    pub seconds: f64,
    /// Fastest round.
    pub best_s: f64,
    /// Longest submission of all runs.
    pub longest_s: f64,
}

/// The twin: outputs, final window and snapshot windows of `case`.
pub fn twin(case: &ConvCase) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
    let s = &case.shape;
    let c = s.channels() as usize;
    let stride = ConvCase::stride(s) as usize;
    let pr = s.proj_rows() as usize;
    let mut window = case.window.clone();
    let mut out = Vec::with_capacity(case.rows as usize * c);
    let mut snaps = Vec::new();
    for n in 0..case.rows as usize {
        let row = &case.proj[n * stride..n * stride + pr];
        let o = moe_twin::trunk::conv_ref(s, &case.taps, row, &mut window);
        out.extend_from_slice(&o[..c]);
        if case.snapshots.contains(&(n as u32)) {
            snaps.push(window.clone());
        }
    }
    (out, window, snaps)
}

/// Bytes of the buffers of a run: pool, work (with the edge region of a
/// row-parallel plan), parameters, control.
pub fn conv_bytes(case: &ConvCase, kernel: ConvKernel) -> [u64; 4] {
    let s = &case.shape;
    let slots = 2 + case.snapshots.len() as u64;
    let pool = u64::from(s.layer_words()) * slots * 4;
    let edge = match kernel {
        ConvKernel::Rows => 0,
        ConvKernel::Par(p) => p.edge_words(s, case.rows),
        ConvKernel::Fused(p) => p.edge_words(s, case.rows),
        // The largest edge region of any plan the profile could pick.
        ConvKernel::Auto => ConvParPlan::candidates()
            .iter()
            .map(|p| p.edge_words(s, case.rows))
            .max()
            .unwrap_or(0),
    };
    let work = (u64::from(case.rows) * u64::from(ConvCase::stride(s)) + edge) * 4;
    let table = (1 + 2 * case.snapshots.len() as u32).next_multiple_of(4);
    let params = u64::from(table + s.channels() * s.taps) * 4;
    [pool, work, params, 64]
}

struct ConvRig {
    pool: crate::gdp::GdpStatePool,
    pool_size: u64,
    work: BufferId,
    params: BufferId,
    ctl: BufferId,
    taps_base: u32,
}

impl ConvRig {
    fn new(
        gpu: &mut Gpu,
        case: &ConvCase,
        kernel: ConvKernel,
        ledger: &mut Ledger,
    ) -> Result<ConvRig> {
        let bytes = conv_bytes(case, kernel);
        let pool_size = bytes[0].next_multiple_of(16);
        if pool_size >= ledger.per_buffer || ledger.held + pool_size > ledger.limit {
            return Err(Error::Range(format!(
                "state pool of {pool_size} bytes exceeds the memory limits"
            )));
        }
        let slots = 2 + case.snapshots.len() as u32;
        let pool = crate::gdp::GdpStatePool::new(gpu, case.shape, 1, slots)?;
        ledger.held += pool_size;
        ledger.peak = ledger.peak.max(ledger.held);
        let mut made = Vec::new();
        let mut created = || -> Result<[BufferId; 3]> {
            for &b in &bytes[1..] {
                made.push(ledger.create(gpu, b, false)?);
            }
            Ok([made[0], made[1], made[2]])
        };
        match created() {
            Ok([work, params, ctl]) => Ok(ConvRig {
                pool,
                pool_size,
                work,
                params,
                ctl,
                taps_base: (1 + 2 * case.snapshots.len() as u32).next_multiple_of(4),
            }),
            Err(e) => {
                for b in made {
                    ledger.destroy(gpu, b);
                }
                ledger.held = ledger.held.saturating_sub(pool_size);
                pool.free(gpu);
                Err(e)
            }
        }
    }

    fn upload(&self, gpu: &mut Gpu, case: &ConvCase) -> Result<()> {
        let s = &case.shape;
        self.pool.import(
            gpu,
            0,
            &[moe_twin::trunk::GdpLayerData {
                z: vec![0.0; s.z_len() as usize],
                window: case.window.clone(),
            }],
        )?;
        gpu.write_f32(self.work, 0, &case.proj)?;
        let mut t = vec![case.snapshots.len() as u32];
        for (i, &r) in case.snapshots.iter().enumerate() {
            t.push(r);
            t.push(self.pool.slot_base(2 + i as u32));
        }
        gpu.write_u32(self.params, 0, &t)?;
        gpu.write_f32(self.params, u64::from(self.taps_base), &case.taps)?;
        gpu.write_u32(self.ctl, 0, &[1, 1, 1, 0, 1, case.rows, 0, 0])
    }

    /// The commands of `kernel` (submissions separated by [`Cmd::Barrier`]),
    /// each dispatch checked on the host. The row kernel is cut into
    /// submissions of `seg_rows` rows; the row-parallel one runs its edge
    /// copy in one submission and its blocks in submissions of
    /// `seg_rows / block` blocks.
    fn commands(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        case: &ConvCase,
        kernel: ConvKernel,
        seg_rows: u32,
    ) -> Result<Vec<Cmd>> {
        let s = &case.shape;
        let ch = s.channels();
        let kernel = kernel.resolve(gpu.caps(), case.rows);
        let mut base = [0u32; PC_WORDS];
        base[1] = 0;
        base[2] = ConvCase::stride(s);
        base[3] = self.taps_base;
        base[4] = self.pool.slot_base(0);
        base[5] = self.pool.slot_base(1);
        base[6] = 0;
        base[7] = self.pool.window_offset(0);
        base[8] = case.rows * ConvCase::stride(s);
        base[11] = case.rows;
        let mut buffers = [self.ctl; crate::device::BINDINGS];
        buffers[1] = self.pool.buffer;
        buffers[2] = self.work;
        buffers[3] = self.work;
        buffers[4] = self.params;
        buffers[5] = self.params;
        let mut out = Vec::new();
        let mut push = |gpu: &mut Gpu,
                        pipe,
                        pc: [u32; PC_WORDS],
                        grid: [u32; 3],
                        spans: Vec<Span>,
                        id: &str|
         -> Result<()> {
            let d = Dispatch {
                kernel: 0,
                buffers,
                pc,
                grid,
            };
            check_spans(gpu, &d, &spans, id)?;
            if !out.is_empty() {
                out.push(Cmd::Barrier);
            }
            out.push(Cmd::Dispatch {
                pipeline: pipe,
                buffers,
                pc,
                grid: GridSrc::Fixed(grid),
            });
            Ok(())
        };
        match kernel {
            ConvKernel::Rows => {
                let key = PfKey::Conv {
                    channels: ch,
                    taps: s.taps,
                };
                let pipe = pipeline(gpu, kernels, &key)?;
                let units = ch.div_ceil(64);
                let seg = seg_rows.clamp(1, case.rows.max(1));
                let mut first = 0;
                while first < case.rows {
                    let mut pc = base;
                    pc[10] = first;
                    pc[11] = seg.min(case.rows - first);
                    let spans = self.spans_rows(case, &pc);
                    push(gpu, pipe, pc, [1, units, 1], spans, &key.id())?;
                    first += seg;
                }
            }
            ConvKernel::Par(plan) => {
                plan.check(s)?;
                let blocks = plan.blocks(case.rows);
                for edge in [true, false] {
                    let key = ConvParKey {
                        channels: ch,
                        taps: s.taps,
                        plan,
                        edge,
                    };
                    let pipe = pipeline(gpu, kernels, &PfKey::ConvPar(key))?;
                    let per = if edge {
                        blocks
                    } else {
                        (seg_rows / plan.block).max(1)
                    };
                    let mut u0 = 0;
                    while u0 < blocks {
                        let n = per.min(blocks - u0);
                        let mut pc = base;
                        pc[15] = u0;
                        let spans = self.spans_par(case, &key, &pc, u0, n);
                        push(gpu, pipe, pc, [key.x_groups(), n, 1], spans, &key.id())?;
                        u0 += n;
                    }
                }
            }
            ConvKernel::Fused(plan) => {
                plan.check(s)?;
                let blocks = plan.blocks(case.rows);
                let pk = ConvParPlan {
                    block: plan.block,
                    lanes: 64,
                };
                let edge = ConvParKey {
                    channels: ch,
                    taps: s.taps,
                    plan: pk,
                    edge: true,
                };
                let pipe = pipeline(gpu, kernels, &PfKey::ConvPar(edge))?;
                let mut pc = base;
                pc[15] = 0;
                let spans = self.spans_par(case, &edge, &pc, 0, blocks);
                push(
                    gpu,
                    pipe,
                    pc,
                    [edge.x_groups(), blocks, 1],
                    spans,
                    &edge.id(),
                )?;
                let key = super::gdpfuse::ConvFuseKey { shape: *s, plan };
                let pipe = fuse_pipeline(gpu, kernels, &key)?;
                // The fused kernel touches what the row-parallel one does.
                let same = ConvParKey {
                    edge: false,
                    ..edge
                };
                let per = (seg_rows / plan.block).max(1);
                let mut u0 = 0;
                while u0 < blocks {
                    let n = per.min(blocks - u0);
                    let mut pc = base;
                    pc[15] = u0;
                    let spans = self.spans_par(case, &same, &pc, u0, n);
                    push(gpu, pipe, pc, [s.heads, n, 1], spans, &key.id())?;
                    u0 += n;
                }
            }
            ConvKernel::Auto => return Err(Error::Plan("convolution not resolved".into())),
        }
        Ok(out)
    }

    /// Word ranges of one dispatch of the row kernel.
    fn spans_rows(&self, case: &ConvCase, pc: &[u32; PC_WORDS]) -> Vec<Span> {
        let s = &case.shape;
        let w = u64::from;
        let c = w(s.channels());
        let win = c * w(s.taps - 1);
        let snaps = case.snapshots.len() as u64;
        let (first, end) = (pc[10], pc[10] + pc[11]);
        let src = if first == 0 { pc[4] } else { pc[5] };
        let mut v = vec![
            Span::read(0, w(pc[0]) * 8, w(pc[0]) * 8 + 8),
            Span::read(1, w(src) + w(pc[7]), w(src) + w(pc[7]) + win),
            Span::write(1, w(pc[5]) + w(pc[7]), w(pc[5]) + w(pc[7]) + win),
            Span::read(4, w(pc[3]), w(pc[3]) + c * w(s.taps)),
            Span::read(4, w(pc[6]), w(pc[6]) + 1 + 2 * snaps),
        ];
        for i in 0..snaps {
            let b = w(self.pool.slot_base(2 + i as u32)) + w(pc[7]);
            v.push(Span::write(1, b, b + win));
        }
        if end > first {
            v.push(Span::write(
                3,
                w(pc[1]) + w(first) * w(pc[2]),
                w(pc[1]) + w(end - 1) * w(pc[2]) + c,
            ));
        }
        v
    }

    /// Word ranges of one dispatch of the row-parallel kernels over the
    /// blocks `u0..u0 + n`.
    fn spans_par(
        &self,
        case: &ConvCase,
        key: &ConvParKey,
        pc: &[u32; PC_WORDS],
        u0: u32,
        n: u32,
    ) -> Vec<Span> {
        let s = &case.shape;
        let w = u64::from;
        let c = w(s.channels());
        let k1 = w(s.taps - 1);
        let win = c * k1;
        let bl = w(key.plan.block);
        let rows = w(pc[11]);
        let snaps = case.snapshots.len() as u64;
        // Rows a block reads or writes (loads are clamped to the last row).
        let row_span = |first: u64, end: u64| -> (u64, u64) {
            let end = end.min(rows).max(first + 1);
            (
                w(pc[1]) + first.min(rows - 1) * w(pc[2]),
                w(pc[1]) + (end - 1).min(rows - 1) * w(pc[2]) + c,
            )
        };
        let edges = (w(pc[8]) + w(u0) * win, w(pc[8]) + w(u0 + n) * win);
        let mut v = vec![Span::read(0, w(pc[0]) * 8, w(pc[0]) * 8 + 8)];
        if key.edge {
            v.push(Span::read(
                1,
                w(pc[4]) + w(pc[7]),
                w(pc[4]) + w(pc[7]) + win,
            ));
            if u0 + n > 1 {
                let first = (w(u0.max(1)) * bl).saturating_sub(k1);
                let (a, b) = row_span(first, w(u0 + n - 1) * bl);
                v.push(Span::read(3, a, b));
            }
            v.push(Span::write(3, edges.0, edges.1));
        } else {
            let (a, b) = row_span(w(u0) * bl, w(u0 + n) * bl);
            v.push(Span::write(3, a, b));
            v.push(Span::read(3, edges.0, edges.1));
            v.push(Span::read(4, w(pc[3]), w(pc[3]) + c * w(s.taps)));
            v.push(Span::read(4, w(pc[6]), w(pc[6]) + 1 + 2 * snaps));
            v.push(Span::write(
                1,
                w(pc[5]) + w(pc[7]),
                w(pc[5]) + w(pc[7]) + win,
            ));
            for i in 0..snaps {
                let b = w(self.pool.slot_base(2 + i as u32)) + w(pc[7]);
                v.push(Span::write(1, b, b + win));
            }
        }
        v
    }
    fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        for b in [self.work, self.params, self.ctl] {
            ledger.destroy(gpu, b);
        }
        ledger.held = ledger.held.saturating_sub(self.pool_size);
        self.pool.free(gpu);
    }
}

/// Runs the convolution of `case` with `kernel`, cut into submissions of
/// `seg_rows` rows, reads back outputs, window and snapshots, then times it
/// `rounds` times (on the outputs the first run left; the work is the
/// same). Every buffer is counted in `ledger`; every dispatch's buffer
/// ranges are checked on the host before anything runs.
pub fn run_conv_in(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    case: &ConvCase,
    kernel: ConvKernel,
    seg_rows: u32,
    rounds: usize,
    ledger: &mut Ledger,
) -> Result<ConvRun> {
    let rig = ConvRig::new(gpu, case, kernel, ledger)?;
    let r = (|| -> Result<ConvRun> {
        let cmds = rig.commands(gpu, kernels, case, kernel, seg_rows)?;
        rig.upload(gpu, case)?;
        let subs: Vec<Vec<Cmd>> = cmds
            .split(|x| matches!(x, Cmd::Barrier))
            .map(|x| x.to_vec())
            .collect();
        let st = gpu.run_once(&subs)?;
        let s = &case.shape;
        let c = s.channels() as usize;
        let stride = ConvCase::stride(s) as usize;
        let all = gpu.read_f32(rig.work, 0, case.rows as usize * stride)?;
        let out: Vec<f32> = all.chunks(stride).flat_map(|r| r[..c].to_vec()).collect();
        let window = rig.pool.export(gpu, 1)?.remove(0).window;
        let mut snaps = Vec::new();
        for i in 0..case.snapshots.len() {
            snaps.push(rig.pool.export(gpu, 2 + i as u32)?.remove(0).window);
        }
        let mut longest = st.longest_s;
        let mut t = Vec::new();
        for _ in 0..rounds {
            let st = gpu.run_once(&subs)?;
            longest = longest.max(st.longest_s);
            t.push(st.seconds.iter().sum::<f64>());
        }
        t.sort_by(|a, b| a.total_cmp(b));
        Ok(ConvRun {
            out,
            window,
            snaps,
            seconds: t.get(t.len() / 2).copied().unwrap_or(0.0),
            best_s: t.first().copied().unwrap_or(0.0),
            longest_s: longest,
        })
    })();
    rig.free(gpu, ledger);
    r
}

/// Whether two runs (or a run and the twin) agree bit for bit (up to the
/// sign of a zero): numbers of differing outputs, window and snapshot values.
pub fn differences(
    run: &ConvRun,
    want: &(Vec<f32>, Vec<f32>, Vec<Vec<f32>>),
) -> (usize, usize, usize) {
    let d = |a: &[f32], b: &[f32]| -> usize {
        if a.len() != b.len() {
            return a.len().max(b.len());
        }
        a.iter()
            .zip(b)
            .filter(|(x, y)| !mathfn::same_bits(**x, **y))
            .count()
    };
    let s = run
        .snaps
        .iter()
        .zip(&want.2)
        .map(|(a, b)| d(a, b))
        .sum::<usize>()
        + run.snaps.len().abs_diff(want.2.len());
    (d(&run.out, &want.0), d(&run.window, &want.1), s)
}

/// The row-parallel plan that fits an edge region of `words` words for a
/// chunk of `rows` rows: `plan` itself, or the same with a larger block
/// (fewer edges; same bits). `None` if no block up to 64 fits.
pub fn fit_plan(plan: ConvParPlan, shape: &GdpShape, rows: u32, words: u64) -> Option<ConvParPlan> {
    let mut p = plan;
    while p.block <= 64 {
        if p.check(shape).is_ok() && p.edge_words(shape, rows) <= words {
            return Some(p);
        }
        p.block *= 2;
    }
    None
}

/// Where the convolution of one layer reads and writes (word offsets).
#[derive(Debug, Clone, Copy)]
pub struct ConvStages {
    /// State pool.
    pub pool: BufferId,
    /// Work buffer.
    pub work: BufferId,
    /// Parameter buffer.
    pub params: BufferId,
    /// Projections: base and stride.
    pub proj: (u32, u32),
    /// Taps base in the parameter buffer.
    pub taps: u32,
    /// Slot read before the first row (base).
    pub src_slot: u32,
    /// Slot written (base).
    pub dst_slot: u32,
    /// Snapshot table base.
    pub snap_base: u32,
    /// Window offset of the layer inside a slot.
    pub window: u32,
    /// Free region of the work buffer for the edges: base and words.
    pub edge: (u32, u64),
    /// Rows of the chunk.
    pub rows: u32,
}

/// The pieces of the convolution of one layer: the row kernel (cut along
/// the rows), or the edge copy and the row-parallel kernel (cut along
/// their blocks). A row-parallel plan whose edges do not fit the free
/// region falls back to the row kernel (same bits).
pub fn conv_pieces(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    label: &str,
    shape: GdpShape,
    kernel: ConvKernel,
    at: &ConvStages,
    cost: &super::ops::PfCost,
) -> Result<Vec<super::ops::Piece>> {
    use super::ops::{Cut, Live, Piece, work};
    let ch = shape.channels();
    let mut pc = [0u32; PC_WORDS];
    pc[1] = at.proj.0;
    pc[2] = at.proj.1;
    pc[3] = at.taps;
    pc[4] = at.src_slot;
    pc[5] = at.dst_slot;
    pc[6] = at.snap_base;
    pc[7] = at.window;
    pc[8] = at.edge.0;
    pc[10] = 0;
    pc[11] = at.rows;
    let buffers = [at.pool, at.work, at.work, at.params, at.params];
    let plan = match kernel.resolve(gpu.caps(), at.rows) {
        ConvKernel::Par(p) => fit_plan(p, &shape, at.rows, at.edge.1),
        ConvKernel::Fused(f) => {
            return fused_pieces(gpu, kernels, label, shape, f, at, cost, pc, buffers);
        }
        ConvKernel::Rows | ConvKernel::Auto => None,
    };
    let Some(plan) = plan else {
        let pipe = pipeline(
            gpu,
            kernels,
            &PfKey::Conv {
                channels: ch,
                taps: shape.taps,
            },
        )?;
        let units = ch.div_ceil(64);
        return Ok(vec![Piece {
            stage: work(
                format!("{label} convolution"),
                pipe,
                buffers,
                pc,
                1,
                units,
                0.0,
                true,
            ),
            cut: Cut::Rows,
            live: Live::Fixed(units),
            row_seconds: cost.bytes(f64::from(ch) * 8.0) + 2e-7,
            weight_bytes: 0,
            macs_per_row: 0,
        }]);
    };
    let blocks = plan.blocks(at.rows);
    let mut out = Vec::new();
    for edge in [true, false] {
        let key = ConvParKey {
            channels: ch,
            taps: shape.taps,
            plan,
            edge,
        };
        let pipe = pipeline(gpu, kernels, &PfKey::ConvPar(key))?;
        let rows_per_unit = if edge { shape.taps - 1 } else { plan.block };
        out.push(Piece {
            cut: Cut::Units,
            ..Piece::plain(
                work(
                    format!(
                        "{label} convolution {}",
                        if edge { "edges" } else { "blocks" }
                    ),
                    pipe,
                    buffers,
                    pc,
                    key.x_groups(),
                    blocks,
                    cost.bytes(f64::from(ch) * f64::from(rows_per_unit) * 8.0) + 1e-7,
                    true,
                ),
                Live::Fixed(blocks),
            )
        });
    }
    Ok(out)
}

/// The convolution part of the self test entry `gdp_sequential`: the bit
/// check of the row kernel and every row-parallel plan against the twin
/// (40 rows, snapshots, cut into submissions), microseconds per row and
/// layer per chunk (submissions of at most 1024 rows), and the fastest
/// bit-equal kernel at the largest chunk.
pub fn selftest_section(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    chunks: &[u32],
    rounds: usize,
) -> serde_json::Value {
    use serde_json::json;
    let shape = GdpShape::NANO;
    let mut ledger = Ledger::search();
    let mut ks = vec![ConvKernel::Rows];
    ks.extend(ConvParPlan::candidates().into_iter().map(ConvKernel::Par));
    ks.extend(
        super::gdpfuse::FusePlan::candidates()
            .into_iter()
            .map(ConvKernel::Fused),
    );
    let case = ConvCase::random(shape, 40, 9, &[5, 30]);
    let mut bits = Vec::new();
    let mut ok = Vec::new();
    for &k in &ks {
        let want = twin_of(&case, k);
        let same = run_conv_in(gpu, kernels, &case, k, 14, 0, &mut ledger)
            .map(|r| differences(&r, &want) == (0, 0, 0));
        match same {
            Ok(s) => {
                bits.push(json!({ "check": format!("prefill/{}", k.name()), "ok": s }));
                if s {
                    ok.push(k);
                }
            }
            Err(e) => bits.push(json!({ "check": k.name(), "error": e.to_string() })),
        }
    }
    let largest = chunks.iter().copied().max().unwrap_or(512);
    let mut rows_out = Vec::new();
    let mut best: Option<(f64, String)> = None;
    for &rows in chunks {
        let case = ConvCase::random(shape, rows, 61, &[]);
        for &k in &ok {
            match run_conv_in(gpu, kernels, &case, k, 1024, rounds.max(1), &mut ledger) {
                Ok(r) => {
                    let us = r.seconds / f64::from(rows) * 1e6;
                    rows_out.push(json!({
                        "kernel": k.name(), "chunk": rows, "us_per_row_and_layer": us,
                        "longest_submission_s": r.longest_s,
                    }));
                    if rows == largest && best.as_ref().is_none_or(|(t, _)| us < *t) {
                        best = Some((us, k.name()));
                    }
                }
                Err(e) => rows_out.push(json!({
                    "kernel": k.name(), "chunk": rows, "error": e.to_string(),
                })),
            }
        }
    }
    let mut out = json!({ "bits": bits, "variants": rows_out });
    if let Some((t, name)) = best {
        out["best"] = json!({ "kernel": name, "chunk": largest, "us_per_row_and_layer": t });
    }
    out
}

/// The pipeline of the fused kernel.
pub fn fuse_pipeline(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    key: &super::gdpfuse::ConvFuseKey,
) -> Result<crate::device::PipelineId> {
    let spirv = kernels.compiler.spirv(&key.glsl()?)?;
    gpu.pipeline(&key.id(), &spirv)
}

/// The pieces of the fused convolution: edge copy and fused kernel, both cut
/// along their blocks. The block grows until the edges fit the free region;
/// there is no fallback (the sequential kernel expects packed keys).
#[allow(clippy::too_many_arguments)]
fn fused_pieces(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    label: &str,
    shape: GdpShape,
    fuse: super::gdpfuse::FusePlan,
    at: &ConvStages,
    cost: &super::ops::PfCost,
    pc: [u32; PC_WORDS],
    buffers: [BufferId; 5],
) -> Result<Vec<super::ops::Piece>> {
    use super::ops::{Cut, Live, Piece, work};
    let mut f = fuse;
    // The packed order follows the lanes the sequential kernel really uses.
    f.lanes = super::gdpseq::usable(
        super::gdpseq::GdpSeqPlan {
            lanes: f.lanes,
            ..super::gdpseq::GdpSeqPlan::DEFAULT
        },
        &shape,
    )
    .lanes;
    while f.edge_words(&shape, at.rows) > at.edge.1 && f.block < 64 {
        f.block *= 2;
    }
    f.check(&shape)?;
    if f.edge_words(&shape, at.rows) > at.edge.1 {
        return Err(Error::Plan(
            "fused convolution: the edges do not fit the free region".into(),
        ));
    }
    let ch = shape.channels();
    let blocks = f.blocks(at.rows);
    let edge = ConvParKey {
        channels: ch,
        taps: shape.taps,
        plan: ConvParPlan {
            block: f.block,
            lanes: 64,
        },
        edge: true,
    };
    let edge_pipe = pipeline(gpu, kernels, &PfKey::ConvPar(edge))?;
    let key = super::gdpfuse::ConvFuseKey { shape, plan: f };
    let fuse_pipe = fuse_pipeline(gpu, kernels, &key)?;
    let mut out = Vec::new();
    for (name, pipe, x, rows_per_unit) in [
        ("edges", edge_pipe, edge.x_groups(), shape.taps - 1),
        ("fused", fuse_pipe, shape.heads, f.block),
    ] {
        out.push(Piece {
            cut: Cut::Units,
            ..Piece::plain(
                work(
                    format!("{label} convolution {name}"),
                    pipe,
                    buffers,
                    pc,
                    x,
                    blocks,
                    cost.bytes(f64::from(ch) * f64::from(rows_per_unit) * 8.0) + 1e-7,
                    true,
                ),
                Live::Fixed(blocks),
            )
        });
    }
    Ok(out)
}

/// The twin of `kernel` over `case` (outputs of the convolution channels,
/// window, snapshot windows).
pub fn twin_of(case: &ConvCase, kernel: ConvKernel) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
    match kernel {
        ConvKernel::Fused(f) => super::gdpfuse::twin(case, f.lanes),
        _ => twin(case),
    }
}
