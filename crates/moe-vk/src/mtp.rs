//! MTP block (draft head of Mistral 5 Nano) on the device.
//!
//! One step takes, per row, a token and a hidden state and returns the
//! hidden state of the draft:
//!
//! ```text
//! x0  = mtp_linear . [RMSNorm(embedding[token]) ; RMSNorm(h_in)]
//! r   = x0 + attention(RMSNorm(x0))          own rows, own indexer
//! u   = moe(RMSNorm(x0), RMSNorm(r))         routed experts on the block input
//! h   = RMSNorm(r + u)
//! ```
//!
//! The embedding table and the output matrix are those of the main model:
//! this module reads the embedding rows from the arena placement it is
//! given, and a [`crate::head::Head`] built over [`MtpOp::head_input`]
//! turns `h` into draft tokens with any of its methods.
//!
//! Composition (five recorded programs per step):
//!
//! ```text
//! pre    mtp-vec (pair of norms), dense mtp_linear, mtp-vec (two norms)
//! attn   the sublayer of `crate::attn` on the block's own store
//! mid    mtp-vec (r, norm), dense gate, dense down-projection,
//!        dense shared w1, mtp-vec (activation), dense shared w2
//! expert the routed-expert block of `crate::expert`
//! post   mtp-vec (latent norm), dense up-projection, mtp-vec (final norm)
//! ```
//!
//! The router (sigmoid, bias, best `k`, weights) runs on the host between
//! `mid` and `expert`, because the expert block takes its selection from
//! the host; it reads `experts` floats per row.
//!
//! Drafting ([`MtpOp::draft`]) runs the step once per depth, feeding the
//! previous draft token and the previous output, and returns the tokens
//! with the head's confidence per depth. The rows it appends to the block's
//! store are removed again afterwards.

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::attn::{
    ATTN_LS, AttnOp, AttnPass, AttnPlacement, AttnShape, AttnSpec, AttnWeights, MatRef, build,
    dense_stages,
};
use crate::device::{BufferId, Gpu, PC_WORDS, PipelineId, RunMode};
use crate::error::{Error, Result};
use crate::expert::{ExpertBlock, ExpertPlan, ExpertSpec};
use crate::expert_ref::ExpertWeights;
use crate::head::{Head, HeadMethod, SampleSpec};
use crate::kernelgen::{ExpertShape, RowPlan, def, header};
use crate::kernels::{CostModel, Kernels};
use crate::kvstore::{KvStore, StoreRow};
use crate::mathfn;
use crate::pack::PackedMatrix;
use crate::seq::{Program, Stage, Work};

const RMAX: u32 = 8;

/// Sizes of the MTP block outside its attention.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpShape {
    /// Model width `d`.
    pub dim: u32,
    /// Routed experts `E`.
    pub experts: u32,
    /// Experts per row.
    pub top_k: u32,
    /// Latent width `L`.
    pub latent: u32,
    /// Inner width of a routed expert.
    pub expert_hidden: u32,
    /// Inner width of the shared expert.
    pub shared_hidden: u32,
    /// Routed scale.
    pub routed_scale: f32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Activation clamp.
    pub clamp: f32,
}

/// Word offsets of the work regions (each `RMAX` rows).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpLayout {
    /// The shape.
    pub shape: MtpShape,
}

impl MtpLayout {
    fn widths(&self) -> [u32; 16] {
        let s = &self.shape;
        let d = s.dim;
        // HIN PAIR X0 AIN Z M RSUM F GL RR S1 G LAT LATN Y HOUT
        [
            d,
            2 * d,
            d,
            d,
            d,
            d,
            d,
            d,
            s.experts.next_multiple_of(4),
            s.latent,
            s.shared_hidden,
            d,
            s.latent,
            s.latent,
            d,
            d,
        ]
    }
    fn base(&self, region: usize) -> u32 {
        self.widths()[..region].iter().map(|w| w * RMAX).sum()
    }
    fn words(&self) -> u32 {
        self.base(16)
    }
    fn gains(&self) -> [u32; 7] {
        // norm_e, norm_h, attention_norm, pre_norm, ffn_norm, routed_norm, mtp_norm
        let d = self.shape.dim;
        [0, d, 2 * d, 3 * d, 4 * d, 5 * d, 5 * d + self.shape.latent]
    }
    fn name(&self) -> String {
        let s = &self.shape;
        format!(
            "d{}-e{}-l{}-m{}-eps{:08x}-c{:08x}",
            s.dim,
            s.experts,
            s.latent,
            s.shared_hidden,
            s.eps.to_bits(),
            s.clamp.to_bits()
        )
    }
    fn defines(&self) -> String {
        let s = &self.shape;
        let mut o = String::new();
        for (i, name) in REGIONS.iter().enumerate() {
            def(&mut o, name, self.base(i));
        }
        for (name, v) in ["G_E", "G_H", "G_A", "G_Z", "G_F", "G_R", "G_M"]
            .iter()
            .zip(self.gains())
        {
            def(&mut o, name, v);
        }
        def(&mut o, "D", s.dim);
        def(&mut o, "LAT_N", s.latent);
        def(&mut o, "MS", s.shared_hidden);
        let f = |name: &str, v: f32| {
            format!("#define {name} uintBitsToFloat(0x{:08x}u)\n", v.to_bits())
        };
        o.push_str(&f("EPS", s.eps));
        o.push_str(&f("INV_D", 1.0 / s.dim as f32));
        o.push_str(&f("INV_L", 1.0 / s.latent as f32));
        o.push_str(&f("M_CLAMP", s.clamp));
        o.push_str(&f("M_INV_CLAMP", 1.0 / s.clamp));
        o
    }
}

const REGIONS: [&str; 16] = [
    "HIN", "PAIR", "X0", "AIN", "ZIN", "MOUT", "RSUM", "FIN", "GL", "RR", "S1", "GOUT", "LAT",
    "LATN", "YOUT", "HOUT",
];

/// A region of the work buffer of an MTP step (tests and diagnostics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpRegion {
    /// Hidden state fed in.
    HiddenIn = 0,
    /// Block input `x0`.
    X0 = 2,
    /// Attention input (normed `x0`).
    AttnIn = 3,
    /// Attention output.
    AttnOut = 5,
    /// `x0 + attention`.
    AfterAttention = 6,
    /// Router logits.
    GateLogits = 8,
    /// Shared expert output.
    Shared = 11,
    /// Routed output after the up-projection.
    Routed = 14,
    /// Output hidden state.
    HiddenOut = 15,
}

/// Elementwise and norm steps of the block. Unit = one row. p1 mode.
const VEC_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { float a[]; } A;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float w[]; } NW;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint w[]; } EMB;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } TOK;
shared float sh1[LS];
// Value i of a vector: 0 a region, 1 the sum of two, 2 a + (b + c),
// 3 a row of the embedding table (bfloat16, two values per word).
float val(uint kind, uint b1, uint b2, uint b3, uint i) {
    if (kind == 0u) return A.a[b1 + i];
    if (kind == 1u) { PREC float s = A.a[b1 + i] + A.a[b2 + i]; return s; }
    if (kind == 2u) {
        PREC float u = A.a[b2 + i] + A.a[b3 + i];
        PREC float s = A.a[b1 + i] + u;
        return s;
    }
    uint w = EMB.w[b1 + (i >> 1u)];
    return uintBitsToFloat(((w >> ((i & 1u) * 16u)) & 0xFFFFu) << 16u);
}
// RMSNorm of n values with the gain at NW[gb..], result to A[ob..]. Lanes
// take every LS-th value; the partial sums of squares go through a
// pairwise tree.
#define RMS(kind, b1, b2, b3, n, inv_n, gb, ob) { \
    PREC float acc_ = 0.0; \
    for (uint i = lane; i < (n); i += LS) { float v_ = val(kind, b1, b2, b3, i); PREC float sq_ = v_ * v_; acc_ += sq_; } \
    sh1[lane] = acc_; \
    barrier(); \
    for (uint st_ = LS >> 1u; st_ > 0u; st_ >>= 1u) { if (lane < st_) sh1[lane] += sh1[lane + st_]; barrier(); } \
    PREC float mean_ = sh1[0] * (inv_n); \
    PREC float me_ = mean_ + EPS; \
    float scale_ = det_rsqrt(me_); \
    barrier(); \
    for (uint i = lane; i < (n); i += LS) { \
        float v_ = val(kind, b1, b2, b3, i); \
        PREC float t0_ = v_ * scale_; \
        PREC float t1_ = t0_ * NW.w[(gb) + i]; \
        A.a[(ob) + i] = t1_; \
    } }
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint mode = pc.p[1];
    uint o = row * D;
    if (mode == 0u) {
        // p2 word offset of the embedding table, p3 base of the hidden input.
        uint eb = pc.p[2] + TOK.t[row] * (D / 2u);
        RMS(3u, eb, 0u, 0u, D, INV_D, G_E, PAIR + row * 2u * D)
        RMS(0u, pc.p[3] + o, 0u, 0u, D, INV_D, G_H, PAIR + row * 2u * D + D)
    } else if (mode == 1u) {
        RMS(0u, X0 + o, 0u, 0u, D, INV_D, G_A, AIN + o)
        RMS(0u, X0 + o, 0u, 0u, D, INV_D, G_Z, ZIN + o)
    } else if (mode == 2u) {
        for (uint i = lane; i < D; i += LS) A.a[RSUM + o + i] = val(1u, X0 + o, MOUT + o, 0u, i);
        RMS(1u, X0 + o, MOUT + o, 0u, D, INV_D, G_F, FIN + o)
    } else if (mode == 3u) {
        for (uint i = lane; i < MS; i += LS) A.a[S1 + row * MS + i] = det_act(A.a[S1 + row * MS + i]);
    } else if (mode == 4u) {
        RMS(0u, LAT + row * LAT_N, 0u, 0u, LAT_N, INV_L, G_R, LATN + row * LAT_N)
    } else {
        RMS(2u, RSUM + o, YOUT + o, GOUT + o, D, INV_D, G_M, HOUT + o)
    }
}
"#;

fn vec_kernel(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    l: &MtpLayout,
    strict: bool,
) -> Result<PipelineId> {
    let id = format!(
        "mtp-vec/{}/{}",
        l.name(),
        if strict { "strict" } else { "fast" }
    );
    let mut s = header(ATTN_LS, strict, &id);
    s.push_str(&l.defines());
    s.push_str(&mathfn::glsl());
    s.push_str(VEC_BODY);
    build(gpu, kernels, &id, &s)
}

/// The product of the block's input (embedding and hidden state side by side) for the context
/// rows of a pass: whole tiles of four matrix rows. `None` for one row alone, where the
/// standard kernel stays.
fn context_input(
    format: crate::kernelgen::WeightFormat,
    cols: u32,
    rows: u32,
    strict: bool,
) -> Option<crate::trunkgen::ProdKey> {
    (rows > 1).then_some(crate::trunkgen::ProdKey {
        format,
        cols,
        rows,
        plan: RowPlan::WIDE,
        strict,
        epilogue: crate::trunkgen::Epilogue::Store,
        variant: crate::variant::dense::DenseVariant::Tile {
            g: 4,
            shuffle: false,
            rowvec: false,
            fma: false,
            word: false,
            // The decoder of integer codes; other formats keep theirs.
            bfe: matches!(format.code, crate::kernelgen::Code::Int(_)),
            w32: rows == 8,
        },
    })
}

/// RMSNorm in the order of the kernel: the stream read of the trunk twin
/// with one stream and factor 1.
pub fn rms_norm_ref(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    moe_twin::trunk::read_ref(x, x.len(), &[1.0], gain, eps)
}

/// The router on the host (the twin of the router kernel, see
/// [`moe_twin::moe::route`]): keys, selection and weights.
pub fn route(
    logits: &[f32],
    bias: &[f32],
    top_k: usize,
    scale: f32,
) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let r = moe_twin::moe::route(logits, bias, top_k, scale);
    (r.keys, r.chosen, r.weights)
}

/// The weights of the MTP block on the host.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpWeights {
    /// `mtp_linear`, `d` rows of `2 d`.
    pub linear: PackedMatrix,
    /// Router `gate`, `E` rows of `d`.
    pub gate: PackedMatrix,
    /// Latent down-projection, `L` rows of `d`.
    pub down: PackedMatrix,
    /// Latent up-projection, `d` rows of `L`.
    pub up: PackedMatrix,
    /// Shared expert `w1`.
    pub shared_w1: PackedMatrix,
    /// Shared expert `w2`.
    pub shared_w2: PackedMatrix,
    /// Gains: `mtp_norm_e`, `mtp_norm_h`, `attention_norm`,
    /// `shortcut_moe_pre_norm`, `ffn_norm` (`d` each), `routed_expert_norm`
    /// (`L`), `mtp_norm` (`d`).
    pub gains: Vec<f32>,
    /// Router biases (`E`).
    pub router_bias: Vec<f32>,
    /// The attention of the block.
    pub attn: AttnWeights,
    /// The routed experts.
    pub experts: Vec<ExpertWeights>,
}

/// Where the weights of the block are.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MtpPlacement {
    /// `mtp_linear`.
    pub linear: MatRef,
    /// `gate`.
    pub gate: MatRef,
    /// Down-projection.
    pub down: MatRef,
    /// Up-projection.
    pub up: MatRef,
    /// Shared `w1`.
    pub shared_w1: MatRef,
    /// Shared `w2`.
    pub shared_w2: MatRef,
    /// Attention matrices.
    pub attn: AttnPlacement,
    /// Expert records (unit = one record).
    pub experts: usize,
}

impl MtpWeights {
    /// Reserves room in an arena plan.
    pub fn place(&self, plan: &mut ArenaPlan) -> Result<MtpPlacement> {
        let shape = self
            .experts
            .first()
            .ok_or_else(|| Error::Range("mtp: no experts".into()))?
            .shape;
        Ok(MtpPlacement {
            linear: MatRef::place(plan, "mtp.linear", &self.linear)?,
            gate: MatRef::place(plan, "mtp.gate", &self.gate)?,
            down: MatRef::place(plan, "mtp.down", &self.down)?,
            up: MatRef::place(plan, "mtp.up", &self.up)?,
            shared_w1: MatRef::place(plan, "mtp.shared_w1", &self.shared_w1)?,
            shared_w2: MatRef::place(plan, "mtp.shared_w2", &self.shared_w2)?,
            attn: self.attn.place(plan, "mtp.attn")?,
            experts: plan.place(
                "mtp.experts",
                self.experts.len() as u64,
                u64::from(shape.record_words()) * 4,
            )?,
        })
    }

    /// Uploads everything.
    pub fn upload(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &mut Arena,
        at: &MtpPlacement,
        mode: UploadMode,
    ) -> Result<()> {
        for (m, r) in [
            (&self.linear, at.linear),
            (&self.gate, at.gate),
            (&self.down, at.down),
            (&self.up, at.up),
            (&self.shared_w1, at.shared_w1),
            (&self.shared_w2, at.shared_w2),
        ] {
            arena.upload(gpu, kernels, r.placement, &m.bytes(), mode)?;
        }
        self.attn.upload(gpu, kernels, arena, &at.attn, mode)?;
        let mut bytes = Vec::new();
        for e in &self.experts {
            bytes.extend(e.record().iter().flat_map(|w| w.to_le_bytes()));
        }
        arena.upload(gpu, kernels, at.experts, &bytes, mode)?;
        Ok(())
    }
}

/// Description of an MTP block.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpSpec {
    /// Shape outside the attention.
    pub shape: MtpShape,
    /// Shape of the attention.
    pub attn: AttnShape,
    /// Where the weights are.
    pub weights: MtpPlacement,
    /// The embedding table of the main model (BF16, one row per token, in
    /// one arena buffer).
    pub embedding: MatRef,
    /// Gains ([`MtpWeights::gains`]).
    pub gains: Vec<f32>,
    /// Norm gains and biases of the attention's indexer.
    pub attn_norms: Vec<f32>,
    /// Router biases.
    pub router_bias: Vec<f32>,
    /// Row stage.
    pub stage: u32,
    /// Largest context of the block's attention.
    pub max_context: u32,
    /// `precise` arithmetic.
    pub strict: bool,
}

/// Where the hidden state of a step comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiddenSource {
    /// The caller put it into the input region ([`MtpOp::hidden_input`]).
    Input,
    /// The output of the previous step, row by row (draft steps after the
    /// first).
    PreviousOutput,
}

/// What one step did.
#[derive(Debug, Clone, PartialEq)]
pub struct MtpPass {
    /// The attention pass.
    pub attn: AttnPass,
    /// Dispatches with work, all programs together.
    pub dispatches: u32,
    /// Submissions.
    pub submissions: u32,
    /// Seconds, all programs together.
    pub seconds: f64,
    /// Router keys per row (`E` each).
    pub router_keys: Vec<f32>,
    /// Chosen experts per row (`top_k` each).
    pub chosen: Vec<u32>,
}

/// One draft token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DraftToken {
    /// The token.
    pub token: u32,
    /// Confidence of the head for it (see [`crate::head::HeadChoice`]).
    pub confidence: f32,
    /// The head method that produced it.
    pub method: HeadMethod,
}

/// A recorded MTP block.
#[derive(Debug)]
pub struct MtpOp {
    /// Stage lists of `pre` (two hidden sources), `mid` and `post`, with
    /// local count sources (0: rows).
    lists: [Vec<Stage>; 4],
    spec: MtpSpec,
    layout: MtpLayout,
    wk: BufferId,
    nw: BufferId,
    tok: BufferId,
    pre: [Program; 2],
    mid: Program,
    post: Program,
    counts: [Vec<(usize, u32)>; 3],
    attn: AttnOp,
    experts: ExpertBlock,
    /// Expert kernel variant of the passes built by [`MtpOp::pass_stages`].
    expert_variant: crate::kernel_choice::ExpertKernel,
}

impl MtpOp {
    /// Chooses the expert kernel variant of the stages that
    /// [`MtpOp::pass_stages`] builds from now on (the block runs at its
    /// row stage, see [`MtpSpec::stage`]).
    pub fn set_expert_variant(&mut self, v: crate::kernel_choice::ExpertKernel) {
        self.expert_variant = v;
    }

    /// Pipelines of the block's dense products at its row stage.
    pub(crate) fn products(&self, gpu: &mut Gpu, kernels: &mut Kernels) -> Result<Vec<PipelineId>> {
        use crate::kernelgen::{DenseKey, KernelKey};
        let w = self.spec.weights;
        [w.linear, w.gate, w.down, w.up, w.shared_w1, w.shared_w2]
            .iter()
            .map(|m| {
                let key = DenseKey {
                    format: m.format,
                    cols: m.cols,
                    rows: self.spec.stage,
                    plan: RowPlan::WIDE,
                    strict: self.spec.strict,
                };
                kernels.pipeline(gpu, &KernelKey::Dense(key))
            })
            .collect()
    }

    /// Takes the products as `kernels` makes them now in place of `old`
    /// ([`MtpOp::products`] from before a change of their rounding). What is composed of the
    /// stages of the block has to be dropped by the caller.
    pub(crate) fn renew_products(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        old: &[PipelineId],
        cost: &CostModel,
    ) -> Result<()> {
        let new = self.products(gpu, kernels)?;
        for st in self.lists.iter_mut().flatten() {
            if let Stage::Work(work) = st
                && let Some(i) = old.iter().position(|p| *p == work.pipeline)
            {
                work.pipeline = new[i];
            }
        }
        let [a, b, mid, post] = &self.lists;
        let programs = [
            (&mut self.pre[0], a),
            (&mut self.mid, mid),
            (&mut self.post, post),
        ];
        for (program, stages) in programs {
            let made = Program::build_write(gpu, stages, cost.seconds_per_dispatch)?;
            std::mem::replace(program, made).free(gpu);
        }
        let made = Program::build_write(gpu, b, cost.seconds_per_dispatch)?;
        std::mem::replace(&mut self.pre[1], made).free(gpu);
        Ok(())
    }

    /// The expert kernel variant of the pass stages.
    pub fn expert_variant(&self) -> crate::kernel_choice::ExpertKernel {
        self.expert_variant
    }

    /// Creates buffers and records the programs. `store` is the block's own
    /// key/value store.
    pub fn new(
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &KvStore,
        spec: MtpSpec,
        cost: &CostModel,
    ) -> Result<MtpOp> {
        let s = spec.shape;
        let d = s.dim;
        let layout = MtpLayout { shape: s };
        let g = layout.gains();
        if spec.gains.len() != (g[6] + d) as usize
            || spec.router_bias.len() != s.experts as usize
            || spec.embedding.cols != d
            || !d.is_multiple_of(32)
            || !s.latent.is_multiple_of(32)
            || !s.shared_hidden.is_multiple_of(32)
        {
            return Err(Error::Range(
                "mtp: gains, biases or widths do not match".into(),
            ));
        }
        let emb = arena.plan().placement(spec.embedding.placement)?;
        let [emb_seg] = emb.segments.as_slice() else {
            return Err(Error::Plan(
                "mtp: the embedding table must lie in one arena buffer".into(),
            ));
        };
        let (emb_buf, emb_off) = (arena.buffer(emb_seg.chunk), (emb_seg.offset / 4) as u32);
        let wk = gpu.create_buffer(u64::from(layout.words()) * 4)?;
        let nw = gpu.create_buffer(spec.gains.len() as u64 * 4)?;
        let tok = gpu.create_io_buffer(u64::from(RMAX) * 4)?;
        let made = [wk, nw, tok];
        let result = (|| -> Result<MtpOp> {
            gpu.write_f32(nw, 0, &spec.gains)?;
            let vec = vec_kernel(gpu, kernels, &layout, spec.strict)?;
            let b = |r: usize| layout.base(r);
            let plan = RowPlan::WIDE;
            let w = spec.weights;
            let vec_stage = |mode: u32, p2: u32, p3: u32| {
                vec_stage(vec, [wk, nw, emb_buf, tok, tok], mode, p2, p3, spec.stage)
            };
            let dense = |gpu: &mut Gpu,
                         kernels: &mut Kernels,
                         m: MatRef,
                         x: usize,
                         y: usize,
                         sources: &mut u32,
                         stages: &mut Vec<Stage>|
             -> Result<Vec<(usize, u32)>> {
                dense_stages(
                    gpu,
                    kernels,
                    arena,
                    m,
                    spec.stage,
                    plan,
                    spec.strict,
                    (wk, b(x)),
                    (wk, b(y)),
                    cost,
                    true,
                    sources,
                    stages,
                )
            };
            // pre: once per source of the hidden state.
            let mut pre = Vec::new();
            let mut c_pre = Vec::new();
            let mut lists = Vec::new();
            for hin in [b(0), b(15)] {
                let mut stages = vec![vec_stage(0, emb_off, hin)];
                let mut sources = 1u32;
                c_pre = dense(gpu, kernels, w.linear, 1, 2, &mut sources, &mut stages)?;
                stages.push(vec_stage(1, 0, 0));
                pre.push(Program::build_write(
                    gpu,
                    &stages,
                    cost.seconds_per_dispatch,
                )?);
                lists.push(stages);
            }
            let pre: [Program; 2] = pre
                .try_into()
                .map_err(|_| Error::Plan("mtp: programs".into()))?;
            // mid
            let mut stages = vec![vec_stage(2, 0, 0)];
            let mut sources = 1u32;
            let mut c_mid = dense(gpu, kernels, w.gate, 4, 8, &mut sources, &mut stages)?;
            c_mid.extend(dense(
                gpu,
                kernels,
                w.down,
                4,
                9,
                &mut sources,
                &mut stages,
            )?);
            c_mid.extend(dense(
                gpu,
                kernels,
                w.shared_w1,
                7,
                10,
                &mut sources,
                &mut stages,
            )?);
            stages.push(vec_stage(3, 0, 0));
            c_mid.extend(dense(
                gpu,
                kernels,
                w.shared_w2,
                10,
                11,
                &mut sources,
                &mut stages,
            )?);
            let mid = Program::build_write(gpu, &stages, cost.seconds_per_dispatch)?;
            lists.push(stages);
            // post
            let mut stages = vec![vec_stage(4, 0, 0)];
            let mut sources = 1u32;
            let c_post = dense(gpu, kernels, w.up, 13, 14, &mut sources, &mut stages)?;
            stages.push(vec_stage(5, 0, 0));
            let post = Program::build_write(gpu, &stages, cost.seconds_per_dispatch)?;
            lists.push(stages);
            let attn = AttnOp::new(
                gpu,
                kernels,
                arena,
                store,
                AttnSpec {
                    shape: spec.attn,
                    weights: w.attn,
                    norms: spec.attn_norms.clone(),
                    stage: spec.stage,
                    max_context: spec.max_context,
                    plan,
                    strict: spec.strict,
                    x: wk,
                    x_base: b(3),
                    y: wk,
                    y_base: b(5),
                },
                cost,
            )?;
            let experts = match ExpertBlock::new(
                gpu,
                kernels,
                arena,
                ExpertSpec {
                    shape: ExpertShape {
                        latent: s.latent,
                        hidden: s.expert_hidden,
                        top_k: s.top_k,
                    },
                    experts: s.experts,
                    placement: w.experts,
                    stage: spec.stage,
                    skip_zero: true,
                    strict: spec.strict,
                    plan: ExpertPlan::DEFAULT,
                    x: wk,
                    x_base: b(9),
                    y: wk,
                    y_base: b(12),
                },
                cost,
            ) {
                Ok(e) => e,
                Err(e) => {
                    attn.free(gpu);
                    return Err(e);
                }
            };
            let lists: [Vec<Stage>; 4] = lists
                .try_into()
                .map_err(|_| Error::Plan("mtp: stage lists".into()))?;
            Ok(MtpOp {
                lists,
                spec: spec.clone(),
                layout,
                wk,
                nw,
                tok,
                pre,
                mid,
                post,
                counts: [c_pre, c_mid, c_post],
                attn,
                experts,
                expert_variant: crate::kernel_choice::ExpertKernel::STD,
            })
        })();
        if result.is_err() {
            for b in made {
                gpu.destroy_buffer(b);
            }
        }
        result
    }

    /// Labels of the block's own stages that do not wait for the stages
    /// before them. Every stage of the block reads what an earlier one wrote,
    /// so this must be empty.
    pub fn stages_without_barrier(&self) -> Vec<String> {
        missing_barriers(self.lists.iter().flatten())
    }

    /// The stages that keep the block's own attention rows up to date for context rows: the
    /// stages of [`MtpOp::pass_stages`] up to and including the one that writes the keys,
    /// values and indexer keys of the rows into the pending slots of the store (`attn-post`).
    /// The rest (the attention of the rows, the output projection, router, experts, final
    /// norm) only makes the block's output, which a later draft never reads: a draft step
    /// computes its own first row. Same kernels as the full block, so the stored rows are the
    /// same bits.
    pub fn keep_keys(stages: &mut Vec<Stage>) -> Result<()> {
        let end = stages
            .iter()
            .position(|st| matches!(st, Stage::Work(w) if w.label == "attn-post"))
            .ok_or_else(|| Error::Plan("mtp: no stage writes the keys".into()))?;
        stages.truncate(end + 1);
        Ok(())
    }

    /// A failed draw writes a sentinel. Keep that value in the saved result, but
    /// never let it address the embedding table of the next speculative step.
    pub(crate) fn guard_feedback(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        stage: &mut Stage,
    ) -> Result<()> {
        let Stage::Work(work) = stage else {
            return Err(Error::Plan("missing feedback stage".into()));
        };
        let rows = self.spec.embedding.rows;
        if work.label != "mtp-vec mode 0"
            || rows == 0
            || VEC_BODY.matches("TOK.t[row]").count() != 1
        {
            return Err(Error::Plan("invalid draft feedback".into()));
        }
        let id = format!(
            "mtp-feedback/{}/{rows}/{}",
            self.layout.name(),
            self.spec.strict
        );
        let mut src = header(ATTN_LS, self.spec.strict, &id);
        src.push_str(&self.layout.defines());
        src.push_str(&mathfn::glsl());
        src.push_str(&VEC_BODY.replace("TOK.t[row]", &format!("min(TOK.t[row], {}u)", rows - 1)));
        work.pipeline = build(gpu, kernels, &id, &src)?;
        Ok(())
    }

    /// A recorded draft has at most `rows` live rows. Keep the eight-row
    /// storage, counts and reduction plan; specialize just the matrix loops.
    /// A later context pass still uses the original lists and pipelines.
    fn narrow_draft(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        body: &mut [Stage],
        rows: u32,
    ) -> Result<()> {
        use crate::kernelgen::{DenseKey, KernelKey};
        let w = self.spec.weights;
        let mut seen = Vec::new();
        for mat in [w.linear, w.gate, w.down, w.up, w.shared_w1, w.shared_w2] {
            let key = |rows| {
                KernelKey::Dense(DenseKey {
                    format: mat.format,
                    cols: mat.cols,
                    rows,
                    plan: RowPlan::WIDE,
                    strict: self.spec.strict,
                })
            };
            let wide = kernels.pipeline(gpu, &key(self.spec.stage))?;
            if seen.contains(&wide) {
                continue;
            }
            seen.push(wide);
            let narrow = kernels.pipeline(gpu, &key(rows))?;
            for st in body.iter_mut() {
                if let Stage::Work(work) = st
                    && work.pipeline == wide
                {
                    work.pipeline = narrow;
                    work.label = key(rows).id();
                }
            }
        }
        Ok(())
    }

    /// The token slots of the rows (host-written, one word per row).
    pub fn token_buffer(&self) -> BufferId {
        self.tok
    }

    /// The stages of one step for a program composed by its owner: the
    /// stage lists of the block, its attention (count sources reserved in
    /// `counts`, returned with their base for [`AttnOp::prepare`] with
    /// table `tab`), and the router and experts on the device.
    ///
    /// `rows` is the count source of the block's rows; `router` gives the
    /// buffer and word offset of the router biases and the word holding the
    /// row count (see the router kernel).
    #[allow(clippy::too_many_arguments)]
    pub fn pass_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &KvStore,
        source: HiddenSource,
        tab: BufferId,
        eb: &crate::moe_block::ExpertBuffers,
        layer: u32,
        router: (BufferId, u32, u32),
        rows: usize,
        counts: &mut crate::trunk::CountSources,
    ) -> Result<(Vec<Stage>, crate::attn::AttnSources, usize)> {
        self.pass_stages_for_rows(
            gpu,
            kernels,
            arena,
            store,
            source,
            tab,
            eb,
            layer,
            router,
            rows,
            counts,
            self.spec.stage,
        )
    }

    /// The stages for the context rows of a pass of at most `rows_of` rows, up to the keys,
    /// values and indexer keys later drafts read ([`MtpOp::keep_keys`]). The block is built for
    /// eight rows and its kernels compute eight whatever the pass has; these are the ones for
    /// the rows of the pass, and the product of the input takes four matrix rows past one load
    /// of its activations. The same sums in the same order, so the same bits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn context_stages(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &KvStore,
        tab: BufferId,
        rows: usize,
        rows_of: u32,
        counts: &mut crate::trunk::CountSources,
    ) -> Result<(Vec<Stage>, crate::attn::AttnSources, usize)> {
        let mut stages = Vec::new();
        for st in &self.lists[0] {
            let mut st = st.clone();
            if let Stage::Work(w) = &mut st {
                w.weight_bytes_per_unit = 0;
                if w.count_source == 0 {
                    w.count_source = rows;
                } else {
                    let m = self.spec.weights.linear;
                    if let Some(p) = context_input(m.format, m.cols, rows_of, self.spec.strict) {
                        let key = crate::trunkgen::TrunkKey::Prod(p);
                        w.pipeline = crate::trunk::pipeline(gpu, kernels, &key)?;
                        // By its first letters the order of a pass knows a product.
                        w.label = format!("dense/context/{}", key.id());
                        w.x_groups = key.x_groups();
                        w.max_units = w.pc[1].div_ceil(p.rows_per_unit());
                    } else {
                        // The kernel of the draft itself, over the same units.
                        let key = crate::kernelgen::KernelKey::Dense(crate::kernelgen::DenseKey {
                            format: m.format,
                            cols: m.cols,
                            rows: 1,
                            plan: RowPlan::WIDE,
                            strict: self.spec.strict,
                        });
                        w.pipeline = kernels.pipeline(gpu, &key)?;
                        w.label = key.id();
                    }
                    w.count_source = counts.fixed(w.max_units);
                }
            }
            stages.push(st);
        }
        let (mut local, src) = self
            .attn
            .build_stages(gpu, kernels, arena, store, rows_of, tab)?;
        let base = counts.reserve(src.sources);
        for st in &mut local {
            if let Stage::Work(w) = st {
                w.count_source += base;
                w.weight_bytes_per_unit = 0;
            }
        }
        stages.extend(local);
        MtpOp::keep_keys(&mut stages)?;
        Ok((stages, src, base))
    }

    /// [`MtpOp::pass_stages`] for a caller that promises at most `most` live rows (1, 2, 4, or
    /// the stage of the block).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pass_stages_for_rows(
        &self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &KvStore,
        source: HiddenSource,
        tab: BufferId,
        eb: &crate::moe_block::ExpertBuffers,
        layer: u32,
        router: (BufferId, u32, u32),
        rows: usize,
        counts: &mut crate::trunk::CountSources,
        most: u32,
    ) -> Result<(Vec<Stage>, crate::attn::AttnSources, usize)> {
        let s = self.spec.shape;
        let l = &self.layout;
        let stage = most;
        let remap = |list: &[Stage], counts: &mut crate::trunk::CountSources| -> Vec<Stage> {
            let mut out = list.to_vec();
            let mut map: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
            for st in &mut out {
                if let Stage::Work(w) = st {
                    let g = if w.count_source == 0 {
                        rows
                    } else {
                        *map.entry(w.count_source)
                            .or_insert_with(|| counts.fixed(w.max_units))
                    };
                    w.count_source = g;
                    w.weight_bytes_per_unit = 0;
                }
            }
            out
        };
        let mut stages = remap(
            &self.lists[usize::from(source == HiddenSource::PreviousOutput)],
            counts,
        );
        // Attention, its output projection into the block's region.
        let (mut local, src) = self
            .attn
            .build_stages(gpu, kernels, arena, store, stage, tab)?;
        let base = counts.reserve(src.sources);
        for st in &mut local {
            if let Stage::Work(w) = st {
                w.count_source += base;
                w.weight_bytes_per_unit = 0;
            }
        }
        stages.extend(local);
        let mut wo = Vec::new();
        let mut n = 0u32;
        let (act, mx) = self.attn.mixed();
        dense_stages(
            gpu,
            kernels,
            arena,
            self.spec.weights.attn.wo,
            stage,
            RowPlan::WIDE,
            self.spec.strict,
            (act, mx),
            (self.wk, l.base(5)),
            &crate::kernels::CostModel::default(),
            true,
            &mut n,
            &mut wo,
        )?;
        for st in &mut wo {
            if let Stage::Work(w) = st {
                w.count_source = counts.fixed(w.max_units);
                w.weight_bytes_per_unit = 0;
            }
        }
        stages.extend(wo);
        stages.extend(remap(&self.lists[2], counts));
        // Router and experts on the device.
        let es = ExpertShape {
            latent: s.latent,
            hidden: s.expert_hidden,
            top_k: s.top_k,
        };
        let t = crate::trunkgen::RouterTables {
            experts: s.experts,
            top_k: s.top_k,
        };
        let tb = eb.table_base(layer);
        let mb = eb.mask_base(layer);
        let p = arena.plan().placement(self.spec.weights.experts)?;
        let [seg] = p.segments.as_slice() else {
            return Err(Error::Plan(
                "mtp: the experts must lie in one arena buffer".into(),
            ));
        };
        let plan = ExpertPlan::DEFAULT;
        let variant = self.expert_variant;
        let groups =
            crate::choice_expert::router_groups(variant, es, stage, plan, self.spec.strict);
        let router_pipe = crate::trunk::pipeline(
            gpu,
            kernels,
            &crate::trunkgen::TrunkKey::Router(crate::trunkgen::RouterKey {
                experts: s.experts,
                top_k: s.top_k,
                down_z: groups.down_z,
            }),
        )?;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = l.base(8);
        pc[2] = s.experts;
        pc[3] = router.1;
        pc[4] = tb;
        pc[5] = (seg.offset / 4) as u32;
        pc[6] = es.record_words();
        pc[7] = s.routed_scale.to_bits();
        pc[8] = groups.up;
        pc[9] = groups.down;
        pc[10] = router.2;
        stages.push(Stage::Work(Work {
            label: "mtp router".into(),
            pipeline: router_pipe,
            buffers: [self.wk, eb.tables, router.0, router.0, router.0],
            pc,
            x_groups: 1,
            max_units: 1,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: counts.fixed(1),
        }));
        let chunk = arena.buffer(seg.chunk);
        let items = stage * s.top_k;
        let isrc = counts.fixed(items);
        stages.extend(crate::choice_expert::expert_stages(
            gpu,
            kernels,
            &crate::choice_expert::ExpertOperands {
                label: "mtp",
                variant,
                shape: es,
                stage,
                skip: true,
                strict: self.spec.strict,
                plan,
                records: chunk,
                x: (self.wk, l.base(9), s.latent),
                eb,
                tables: (tb, t),
                mask_base: mb,
                items_source: isrc,
                cost: None,
            },
        )?);
        let slices = variant.slices(es);
        let mix = if slices > 1 {
            crate::choice_expert::pipeline_of(
                gpu,
                kernels,
                &crate::variant::expert::mix_slices_glsl(
                    es,
                    slices,
                    crate::variant::rig::Mode::Full,
                ),
            )?
        } else {
            kernels.pipeline(
                gpu,
                &crate::kernelgen::KernelKey::ExpertMix {
                    shape: es,
                    local_size: 64,
                    strict: self.spec.strict,
                },
            )?
        };
        let mut pc = [0u32; PC_WORDS];
        pc[1] = tb + t.mix();
        pc[2] = 0;
        pc[3] = l.base(12);
        pc[4] = u32::try_from(gpu.buffer_bytes(self.wk)? / 4)
            .map_err(|_| Error::Range("mtp: work buffer beyond 2^32 words".into()))?;
        stages.push(Stage::Work(Work {
            label: "mtp experts mix".into(),
            pipeline: mix,
            buffers: [eb.tables, eb.z, self.wk, self.wk, self.wk],
            pc,
            x_groups: s.latent.div_ceil(64),
            max_units: stage,
            seconds_per_unit: 0.0,
            weight_bytes_per_unit: 0,
            barrier_before: true,
            count_source: rows,
        }));
        stages.extend(remap(&self.lists[3], counts));
        // The block is composed after other stages of the pass (the hidden
        // gather, the head): each of its own stages reads what the stage
        // before it wrote and has to wait for it.
        let missing = self.stages_without_barrier();
        if !missing.is_empty() {
            return Err(Error::Plan(format!(
                "mtp: stages without a barrier before them: {missing:?}"
            )));
        }
        if most < self.spec.stage {
            self.narrow_draft(gpu, kernels, &mut stages, most)?;
        }
        Ok((stages, src, base))
    }

    /// The attention of the block, mutable (planning a pass).
    pub fn attention_mut(&mut self) -> &mut AttnOp {
        &mut self.attn
    }

    /// Where the caller writes the hidden states of the rows (`dim` words
    /// per row) for [`HiddenSource::Input`].
    pub fn hidden_input(&self) -> (BufferId, u32) {
        (self.wk, self.layout.base(0))
    }

    /// Where a step leaves its output; the input of the head for drafts.
    pub fn head_input(&self) -> (BufferId, u32) {
        (self.wk, self.layout.base(15))
    }

    /// Reads a region of row `row` after a step.
    pub fn read(&self, gpu: &Gpu, region: MtpRegion, row: u32) -> Result<Vec<f32>> {
        let i = region as usize;
        // Rows of the router logits are as wide as the gate has rows.
        let w = match region {
            MtpRegion::GateLogits => self.spec.shape.experts,
            _ => self.layout.widths()[i],
        };
        gpu.read_f32(
            self.wk,
            u64::from(self.layout.base(i) + row * w),
            w as usize,
        )
    }

    /// The attention of the block (selection, scores).
    pub fn attention(&self) -> &AttnOp {
        &self.attn
    }

    /// One step for the rows of a pass: `tokens[n]` and the hidden state of
    /// row `n`. Afterwards the pending slots of `store` hold the rows of
    /// this step; the caller commits what it keeps.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &mut KvStore,
        rows: &[StoreRow],
        tokens: &[u32],
        hidden: HiddenSource,
        mode: RunMode,
    ) -> Result<MtpPass> {
        let live = rows.len() as u32;
        if live == 0 || live > self.spec.stage || tokens.len() != rows.len() {
            return Err(Error::Range(format!(
                "mtp: {} rows and {} tokens for row stage {}",
                rows.len(),
                tokens.len(),
                self.spec.stage
            )));
        }
        if tokens.iter().any(|t| *t >= self.spec.embedding.rows) {
            return Err(Error::Range("mtp: token outside the vocabulary".into()));
        }
        gpu.write_u32(self.tok, 0, tokens)?;
        let s = self.spec.shape;
        let counts = |list: &[(usize, u32)]| {
            let mut c = vec![0u32; 1 + list.len()];
            c[0] = live;
            for (source, units) in list {
                c[*source] = *units;
            }
            c
        };
        let (mut dispatches, mut submissions, mut seconds) = (0u32, 0u32, 0f64);
        let mut tally = |st: &crate::counters::PassStats| {
            dispatches += st.dispatches;
            submissions += st.submissions;
            seconds += st.total_s;
        };
        let pre = &self.pre[usize::from(hidden == HiddenSource::PreviousOutput)];
        tally(&pre.run(gpu, &counts(&self.counts[0]), live, mode)?);
        let attn = self.attn.run(gpu, kernels, arena, store, rows, mode)?;
        tally(&attn.stats);
        tally(&self.mid.run(gpu, &counts(&self.counts[1]), live, mode)?);
        // Router on the host.
        let e = s.experts as usize;
        let stride = s.experts;
        let (mut keys, mut sel, mut weights) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..live {
            let logits = gpu.read_f32(self.wk, u64::from(self.layout.base(8) + r * stride), e)?;
            let (k, c, w) = route(
                &logits,
                &self.spec.router_bias,
                s.top_k as usize,
                s.routed_scale,
            );
            keys.extend(k);
            sel.extend(c);
            weights.extend(w);
        }
        let ex = self.experts.run(gpu, &sel, &weights, live, mode)?;
        tally(&ex.stats);
        tally(&self.post.run(gpu, &counts(&self.counts[2]), live, mode)?);
        Ok(MtpPass {
            attn,
            dispatches,
            submissions,
            seconds,
            router_keys: keys,
            chosen: sel,
        })
    }

    /// Drafts up to `specs.len()` tokens for one conversation.
    ///
    /// Before the call the hidden state of the last position is in row 0 of
    /// [`MtpOp::hidden_input`]; `first_token` is the token chosen from the
    /// main logits at that position. `specs[i]` are the sampling parameters
    /// of draft depth `i` (use the parameters, seed and positions of the
    /// target so that a draft equals the target's token whenever the two
    /// distributions agree under the same noise). `head` must read
    /// [`MtpOp::head_input`]. Stops early if the head hands a row back to
    /// the host. The store is left as it was.
    #[allow(clippy::too_many_arguments)]
    pub fn draft(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        arena: &Arena,
        store: &mut KvStore,
        head: &mut Head,
        conversation: u64,
        first_token: u32,
        specs: &[SampleSpec],
        method: HeadMethod,
        shortlist: &[u32],
        mode: RunMode,
    ) -> Result<Vec<DraftToken>> {
        let before = store
            .len(conversation)
            .ok_or_else(|| Error::Range(format!("mtp: no conversation {conversation}")))?;
        let mut out = Vec::new();
        let mut token = first_token;
        let row = [StoreRow {
            conversation,
            parent: None,
        }];
        let mut result = Ok(());
        for (depth, spec) in specs.iter().enumerate() {
            let source = if depth == 0 {
                HiddenSource::Input
            } else {
                HiddenSource::PreviousOutput
            };
            let step = self
                .step(gpu, kernels, arena, store, &row, &[token], source, mode)
                .and_then(|_| store.commit(gpu, &[0]))
                .and_then(|_| {
                    head.sample(gpu, method, std::slice::from_ref(spec), shortlist, mode)
                });
            match step {
                Err(e) => {
                    result = Err(e);
                    break;
                }
                Ok((choices, _)) => match choices[0].token {
                    None => break,
                    Some(t) => {
                        out.push(DraftToken {
                            token: t,
                            confidence: choices[0].confidence,
                            method: choices[0].method,
                        });
                        token = t;
                    }
                },
            }
        }
        store.truncate(conversation, before)?;
        result.map(|_| out)
    }

    /// Releases recordings and buffers.
    pub fn free(self, gpu: &mut Gpu) {
        let [a, b] = self.pre;
        for p in [a, b, self.mid, self.post] {
            p.free(gpu);
        }
        self.attn.free(gpu);
        self.experts.free(gpu);
        for b in [self.wk, self.nw, self.tok] {
            gpu.destroy_buffer(b);
        }
    }
}

/// A stage of the elementwise and norm kernel of the block (mode `mode`,
/// push constants `p2`, `p3`). It always waits for the stages before it:
/// every mode reads what the stage directly before it wrote (mode 0 the
/// hidden input a gather stage just wrote, mode 2 the attention output of
/// the output projection, mode 4 the experts' output of the mix, modes 1, 3
/// and 5 the output of a projection). Without the barrier a device that
/// lets consecutive dispatches overlap reads stale values; Metal under
/// MoltenVK runs them one after the other, so it does not show there.
fn vec_stage(
    pipeline: PipelineId,
    buffers: [BufferId; 5],
    mode: u32,
    p2: u32,
    p3: u32,
    max_units: u32,
) -> Stage {
    let mut pc = [0u32; PC_WORDS];
    pc[1] = mode;
    pc[2] = p2;
    pc[3] = p3;
    Stage::Work(Work {
        label: format!("mtp-vec mode {mode}"),
        pipeline,
        buffers,
        pc,
        x_groups: 1,
        max_units,
        seconds_per_unit: 0.0,
        weight_bytes_per_unit: 0,
        barrier_before: true,
        count_source: 0,
    })
}

/// Labels of the work stages that do not wait for the stages before them.
fn missing_barriers<'a>(stages: impl Iterator<Item = &'a Stage>) -> Vec<String> {
    stages
        .filter_map(|st| match st {
            Stage::Work(w) | Stage::Indirect { work: w, .. } if !w.barrier_before => {
                Some(w.label.clone())
            }
            _ => None,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without a device: every stage of the elementwise kernel of the block
    /// is recorded with a barrier before it, and the check finds a stage
    /// without one.
    #[test]
    fn every_vector_stage_of_the_block_waits_for_the_one_before() {
        let buffers = [
            BufferId(1),
            BufferId(2),
            BufferId(3),
            BufferId(4),
            BufferId(4),
        ];
        let stages: Vec<Stage> = (0..6)
            .map(|mode| vec_stage(PipelineId(7), buffers, mode, 0, 0, 8))
            .collect();
        assert!(missing_barriers(stages.iter()).is_empty());
        let mut without = stages.clone();
        if let Stage::Work(w) = &mut without[2] {
            w.barrier_before = false;
        }
        assert_eq!(missing_barriers(without.iter()), ["mtp-vec mode 2"]);
    }

    #[test]
    fn layout_and_router() {
        let l = MtpLayout {
            shape: MtpShape {
                dim: 3072,
                experts: 512,
                top_k: 10,
                latent: 768,
                expert_hidden: 4096,
                shared_hidden: 4096,
                routed_scale: 3.16,
                eps: 1e-5,
                clamp: 16.0,
            },
        };
        for r in 0..16 {
            assert_eq!(l.base(r) % 4, 0, "region {r}");
        }
        assert!(l.defines().contains("#define HOUT"));
        // Keys: sigmoid plus bias; ties go to the lower index.
        let (keys, sel, w) = route(&[0.0, 0.0, 5.0, -5.0], &[0.0, 0.0, -1.0, 2.0], 3, 2.0);
        assert_eq!(sel, vec![3, 0, 1]);
        assert!((keys[0] - 0.5).abs() < 1e-6);
        let total: f32 = w.iter().sum();
        assert!((total - 2.0).abs() < 1e-5);
        let y = rms_norm_ref(&[3.0, 4.0], &[1.0, 2.0], 0.0);
        assert!(
            (y[0] - 3.0 / 12.5f32.sqrt()).abs() < 1e-6
                && (y[1] - 8.0 / 12.5f32.sqrt()).abs() < 1e-6
        );
    }
}
