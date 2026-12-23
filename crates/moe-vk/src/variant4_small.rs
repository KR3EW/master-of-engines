//! Fourth-round variants: the small kernels of the trunk that run on one or
//! few workgroups and so cost latency, not bandwidth: the paired stream read
//! of a block (`ReadPair`), the weighted sum of the expert outputs with its
//! norm (`MixNorm`) and the router; plus measurement-only rigs for the
//! embedding and for the cost of a dispatch with a barrier.
//!
//! Every variant keeps the order of operations of its standard kernel
//! ([`crate::trunkgen::TrunkKey`]) and is checked against the standard
//! kernel's output on the device, bit for bit (the standard kernels are
//! checked against their scalar twins by the crate's tests):
//!
//! * `pair-pre`: both reads of `ReadPair` from one load of the streams, the
//!   position loop unrolled in the source with the loads of a batch issued
//!   together, the mixes kept in registers;
//! * `mix-pre`: the weights and slots of a row loaded once instead of at
//!   every position, the position loop unrolled with batched loads, the
//!   mixes kept in registers;
//! * `router-reg`: keys and the taken flags of a lane in registers, each of
//!   the `top_k` selections a reduction over the subgroup by shuffles (the
//!   best key, ties to the lower index, NaN as `+inf`: a total order, so any
//!   reduction order gives the same choice), one barrier per row instead of
//!   one per tree step, and the item counts in a register instead of being
//!   read back from memory.

use crate::device::{BufferId, Gpu, PipelineId};
use crate::error::{Error, Result};
use crate::kernelgen::ITEM_WORDS;
use crate::synth::{Rng, random_vec};
use crate::trunk::MAX_STAGE;
use crate::trunkgen::{RouterTables, TrunkKey};
use crate::variant::rig::{Dispatch, KernelSrc, Ledger, Span, Step, check_spans};
use crate::variant3::gdp::{common_head, hexdef, tree};
use crate::variant3::search::{CTL_WORDS, Check3, compare_bits};
use moe_twin::trunk::READ_LS;
use std::fmt::Write as _;

/// Positions per batch of loads.
const BATCH: u32 = 16;

/// The kinds of small kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Small {
    /// Paired stream read (`d`, streams).
    ReadPair,
    /// Expert mix with norm (latent, top_k).
    MixNorm,
    /// Router (experts, top_k).
    Router,
    /// Embedding of the tokens of a pass (measurement only).
    Embed,
    /// An empty dispatch (measurement only): the cost of a dispatch with a
    /// barrier.
    Empty,
}

impl Small {
    /// All kinds.
    pub const ALL: [Small; 5] = [
        Small::ReadPair,
        Small::MixNorm,
        Small::Router,
        Small::Embed,
        Small::Empty,
    ];

    /// Short name.
    pub fn name(self) -> &'static str {
        match self {
            Small::ReadPair => "read-pair",
            Small::MixNorm => "mix-norm",
            Small::Router => "router",
            Small::Embed => "embed",
            Small::Empty => "empty",
        }
    }

    /// The variants of a kind, standard first (`true` = generated).
    pub fn variants(self) -> Vec<(&'static str, bool)> {
        match self {
            Small::ReadPair => vec![("std", false), ("pair-pre", true)],
            Small::MixNorm => vec![("std", false), ("mix-pre", true)],
            Small::Router => vec![("std", false), ("router-reg", true)],
            Small::Embed | Small::Empty => vec![("std", false)],
        }
    }
}

/// Shapes of the small kernels (the model's).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SmallShape {
    /// Model width.
    pub d: u32,
    /// Streams.
    pub streams: u32,
    /// Latent width.
    pub latent: u32,
    /// Routed experts.
    pub experts: u32,
    /// Experts per row.
    pub top_k: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
}

impl SmallShape {
    /// Mistral 5 Nano.
    pub const NANO: SmallShape = SmallShape {
        d: 3072,
        streams: 3,
        latent: 768,
        experts: 512,
        top_k: 10,
        eps: 1e-5,
    };
}

/// The kernel of a variant of a kind (`generated == false`: the standard).
pub fn kernel(kind: Small, generated: bool, shape: &SmallShape) -> Result<KernelSrc> {
    let eps_bits = shape.eps.to_bits();
    let std_key = match kind {
        Small::ReadPair => Some(TrunkKey::ReadPair {
            d: shape.d,
            streams: shape.streams,
            eps_bits,
        }),
        Small::MixNorm => Some(TrunkKey::MixNorm {
            latent: shape.latent,
            top_k: shape.top_k,
            eps_bits,
        }),
        Small::Router => Some(TrunkKey::Router(crate::trunkgen::RouterKey {
            experts: shape.experts,
            top_k: shape.top_k,
            down_z: 0,
        })),
        Small::Embed => Some(TrunkKey::Embed {
            d: shape.d,
            streams: shape.streams,
            pictures: false,
        }),
        Small::Empty => None,
    };
    if !generated {
        return match std_key {
            Some(k) => Ok(KernelSrc {
                id: k.id(),
                glsl: k.glsl()?,
            }),
            None => Ok(empty_kernel()),
        };
    }
    match kind {
        Small::ReadPair => pair_pre(shape),
        Small::MixNorm => mix_pre(shape),
        Small::Router => router_reg(shape),
        _ => Err(Error::Plan(format!("{} has no variant", kind.name()))),
    }
}

fn empty_kernel() -> KernelSrc {
    let id = "variant4/empty/ls64".to_string();
    let mut s = common_head(&id, 64, false);
    s.push_str(
        "layout(std430, set = 0, binding = 3) writeonly buffer B3 { uint o[]; } O;\nvoid main() {\n    if (pc.p[1] == 0x9E3779B9u && gl_LocalInvocationID.x == 0u) O.o[0] = FIRST;\n}\n",
    );
    KernelSrc { id, glsl: s }
}

fn pair_pre(sh: &SmallShape) -> Result<KernelSrc> {
    let (d, st) = (sh.d, sh.streams);
    let ls = READ_LS;
    if !d.is_multiple_of(ls) || !(1..=8).contains(&st) {
        return Err(Error::Plan("read pair: width a multiple of 64".into()));
    }
    let id = format!(
        "variant4/read-pair/d{d}-s{st}-e{:08x}/ls{ls}/pre",
        sh.eps.to_bits()
    );
    let mut s = common_head(&id, ls, false);
    let _ = writeln!(s, "#define DMODEL {d}\n#define NSTREAMS {st}");
    hexdef(&mut s, "M_EPS", sh.eps);
    hexdef(&mut s, "M_INV_D", 1.0 / d as f32);
    s.push_str(&crate::mathfn::glsl());
    s.push_str(
        r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
shared float sh[2 * LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint xb = pc.p[1] + row * pc.p[2] + lane;
"#,
    );
    for o in 0..2 {
        let _ = writeln!(
            s,
            "    uint ob{o} = pc.p[{}] + row * pc.p[{}] + lane;\n    uint pb{o} = pc.p[{}];",
            3 + 3 * o,
            4 + 3 * o,
            5 + 3 * o
        );
        for k in 0..st {
            let _ = writeln!(s, "    float fac{o}_{k} = PF(pb{o} + {k}u);");
        }
        let _ = writeln!(s, "    PREC float acc{o} = 0.0;");
    }
    let nt = d / ls;
    let mut t0 = 0;
    while t0 < nt {
        let t1 = (t0 + BATCH).min(nt);
        for t in t0..t1 {
            for k in 0..st {
                let _ = writeln!(s, "    float x{t}_{k} = F.f[xb + {}u];", k * d + t * ls);
            }
        }
        for t in t0..t1 {
            for o in 0..2 {
                let _ = writeln!(s, "    PREC float m{o}_{t} = 0.0;");
                for k in 0..st {
                    let _ = writeln!(
                        s,
                        "    {{ PREC float t = fac{o}_{k} * x{t}_{k}; m{o}_{t} += t; }}"
                    );
                }
                let _ = writeln!(
                    s,
                    "    {{ PREC float sq = m{o}_{t} * m{o}_{t}; acc{o} += sq; }}"
                );
            }
        }
        t0 = t1;
    }
    tree(&mut s, &["acc0".into(), "acc1".into()], "sh", false);
    for o in 0..2 {
        let _ = writeln!(
            s,
            "    PREC float mean{o} = acc{o} * M_INV_D;\n    PREC float ms{o} = mean{o} + M_EPS;\n    float scale{o} = det_rsqrt(ms{o});"
        );
    }
    let mut t0 = 0;
    while t0 < nt {
        let t1 = (t0 + BATCH).min(nt);
        for t in t0..t1 {
            for o in 0..2 {
                let _ = writeln!(
                    s,
                    "    float g{o}_{t} = PF(pb{o} + NSTREAMS + lane + {}u);",
                    t * ls
                );
            }
        }
        for t in t0..t1 {
            for o in 0..2 {
                let _ = writeln!(
                    s,
                    "    {{ PREC float v = m{o}_{t} * scale{o}; PREC float w = v * g{o}_{t}; F.f[ob{o} + {}u] = w; }}",
                    t * ls
                );
            }
        }
        t0 = t1;
    }
    s.push_str("}\n");
    Ok(KernelSrc { id, glsl: s })
}

fn mix_pre(sh: &SmallShape) -> Result<KernelSrc> {
    let (l, k) = (sh.latent, sh.top_k);
    let ls = READ_LS;
    if !l.is_multiple_of(ls) || !(1..=32).contains(&k) {
        return Err(Error::Plan("mix norm: latent a multiple of 64".into()));
    }
    let id = format!(
        "variant4/mix-norm/l{l}-k{k}-e{:08x}/ls{ls}/pre",
        sh.eps.to_bits()
    );
    let mut s = common_head(&id, ls, false);
    let _ = writeln!(s, "#define LATENT {l}\n#define TOPK {k}");
    hexdef(&mut s, "M_EPS", sh.eps);
    hexdef(&mut s, "M_INV_D", 1.0 / l as f32);
    s.push_str(&crate::mathfn::glsl());
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint t[]; } T;
layout(std430, set = 0, binding = 2) readonly buffer B2 { float z[]; } Z;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
shared float sh[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint mb = pc.p[1] + row * (2u + 2u * TOPK);
    uint count = min(T.t[mb], TOPK);
    uint lb = pc.p[3] + row * LATENT + lane;
    uint ob = pc.p[4] + row * pc.p[5] + lane;
    float fac = PF(pc.p[6]);
"#,
    );
    for j in 0..k {
        let _ = writeln!(
            s,
            "    float w{j} = uintBitsToFloat(T.t[mb + {}u]);\n    uint zb{j} = {j}u < count ? pc.p[2] + T.t[mb + {}u] * LATENT + lane : 0u;",
            3 + 2 * j,
            2 + 2 * j
        );
    }
    s.push_str("    PREC float acc2 = 0.0;\n");
    let nt = l / ls;
    let batch = 4u32;
    let mut t0 = 0;
    while t0 < nt {
        let t1 = (t0 + batch).min(nt);
        for t in t0..t1 {
            for j in 0..k {
                let _ = writeln!(
                    s,
                    "    float z{j}_{t} = {j}u < count ? Z.z[zb{j} + {}u] : 0.0;",
                    t * ls
                );
            }
        }
        for t in t0..t1 {
            let _ = writeln!(s, "    PREC float a{t} = 0.0;");
            for j in 0..k {
                let _ = writeln!(
                    s,
                    "    if ({j}u < count) {{ PREC float term = w{j} * z{j}_{t}; a{t} += term; }}"
                );
            }
            let _ = writeln!(
                s,
                "    PREC float m{t} = 0.0;\n    {{ PREC float tt = fac * a{t}; m{t} += tt; }}\n    F.f[lb + {}u] = m{t};\n    {{ PREC float sq = m{t} * m{t}; acc2 += sq; }}",
                t * ls
            );
        }
        t0 = t1;
    }
    tree(&mut s, &["acc2".into()], "sh", false);
    s.push_str(
        "    PREC float mean = acc2 * M_INV_D;\n    PREC float ms = mean + M_EPS;\n    float scale = det_rsqrt(ms);\n",
    );
    for t in 0..nt {
        let _ = writeln!(
            s,
            "    {{ PREC float v = m{t} * scale; PREC float o = v * PF(pc.p[6] + 1u + lane + {}u); F.f[ob + {}u] = o; }}",
            t * ls,
            t * ls
        );
    }
    s.push_str("}\n");
    Ok(KernelSrc { id, glsl: s })
}

fn router_reg(sh: &SmallShape) -> Result<KernelSrc> {
    let (ne, k) = (sh.experts, sh.top_k);
    let ls = crate::trunkgen::ROUTER_LS;
    if !ne.is_multiple_of(ls) || !(1..=32).contains(&k) || k > ne || ne / ls > 32 {
        return Err(Error::Plan(
            "router: experts a multiple of 64, at most 2048".into(),
        ));
    }
    let t = RouterTables {
        experts: ne,
        top_k: k,
    };
    let id = format!("variant4/router/e{ne}-k{k}/ls{ls}/reg");
    let mut s = common_head(&id, ls, false);
    s.insert_str(
        s.find("// generated").unwrap_or(0),
        "#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require\n",
    );
    for (name, v) in [
        ("NE", ne),
        ("TOPK", k),
        ("NPL", ne / ls),
        ("RMAX", MAX_STAGE),
        ("ITEM_WORDS", ITEM_WORDS),
        ("MIXW", t.mix_words()),
        ("T_ITEMS", t.items()),
        ("T_MIX", t.mix()),
        ("T_KEYS", t.keys()),
        ("T_CHOSEN", t.chosen()),
    ] {
        let _ = writeln!(s, "#define {name} {v}");
    }
    s.push_str(&crate::mathfn::glsl());
    s.push_str(ROUTER_REG_BODY);
    Ok(KernelSrc { id, glsl: s })
}

/// Router with keys in registers and subgroup reductions. Same writes as
/// the standard router, in the same order per word.
const ROUTER_REG_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float f[]; } F;
layout(std430, set = 0, binding = 2) buffer B2 { uint t[]; } T;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
#define NONE 0xFFFFFFFFu

shared float sp[NE];
shared uint sel[RMAX * TOPK];
shared uint ord[RMAX * TOPK];
shared float wb[64];
shared uint wi[64];

// Whether (ok, oi) beats (bk, bi): a key exists, and it is larger, or equal
// with a lower index.
bool better(float ok, uint oi, float bk, uint bi) {
    return oi != NONE && (bi == NONE || ok > bk || (ok == bk && oi < bi));
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint m = min(pc.p[10] == 0u ? LIVE : P.p[pc.p[10]], RMAX);
    uint tb = pc.p[4];
    for (uint n = 0u; n < m; n++) {
        uint lb = pc.p[1] + n * pc.p[2];
        float kv[NPL];
        for (uint j = 0u; j < NPL; j++) {
            uint e = lane + j * LS;
            float pv = det_sigmoid(F.f[lb + e]);
            precise float key = pv + PF(pc.p[3] + e);
            sp[e] = pv;
            T.t[tb + T_KEYS + n * NE + e] = floatBitsToUint(key);
            // The comparison value of the standard router: NaN as +inf,
            // -0 as +0.
            precise float r = isnan(key) ? uintBitsToFloat(0x7f800000u) : key + 0.0;
            kv[j] = r;
        }
        uint taken = 0u;
        barrier();
        for (uint i = 0u; i < TOPK; i++) {
            float best = 0.0;
            uint bidx = NONE;
            for (uint j = 0u; j < NPL; j++) {
                if ((taken & (1u << j)) != 0u) continue;
                uint e = lane + j * LS;
                if (bidx == NONE || kv[j] > best) { best = kv[j]; bidx = e; }
            }
            // Maximum over the subgroup (total order: any order gives it).
            for (uint s = 1u; s < gl_SubgroupSize; s <<= 1u) {
                float ob = subgroupShuffleXor(best, s);
                uint oi = subgroupShuffleXor(bidx, s);
                if (better(ob, oi, best, bidx)) { best = ob; bidx = oi; }
            }
            if (gl_NumSubgroups > 1u) {
                if (gl_SubgroupInvocationID == 0u) { wb[gl_SubgroupID] = best; wi[gl_SubgroupID] = bidx; }
                barrier();
                for (uint g = 0u; g < gl_NumSubgroups; g++) {
                    if (better(wb[g], wi[g], best, bidx)) { best = wb[g]; bidx = wi[g]; }
                }
                barrier();
            }
            uint e = bidx;
            if (e % LS == lane) taken |= 1u << (e / LS);
            if (lane == 0u) {
                sel[n * TOPK + i] = e;
                T.t[tb + T_CHOSEN + n * TOPK + i] = e;
            }
        }
        if (lane == 0u) {
            precise float total = 0.0;
            for (uint i = 0u; i < TOPK; i++) total += sp[sel[n * TOPK + i]];
            float inv = det_recip(total);
            uint mb = tb + T_MIX + n * MIXW;
            T.t[mb] = TOPK;
            T.t[mb + 1u] = 0u;
            for (uint i = 0u; i < TOPK; i++) {
                precise float sw = uintBitsToFloat(pc.p[7]) * sp[sel[n * TOPK + i]];
                precise float w = sw * inv;
                T.t[mb + 3u + 2u * i] = floatBitsToUint(w);
            }
        }
        barrier();
    }
    if (lane != 0u) return;
    uint cnt = 0u;
    for (uint n = 0u; n < m; n++) {
        for (uint i = 0u; i < TOPK; i++) {
            uint key = (sel[n * TOPK + i] << 3u) | n;
            uint j = cnt;
            while (j > 0u && ord[j - 1u] > key) { ord[j] = ord[j - 1u]; j--; }
            ord[j] = key;
            cnt++;
        }
    }
    uint items = 0u;
    uint prev = NONE;
    uint ib = 0u;
    uint c = 0u;
    for (uint k = 0u; k < cnt; k++) {
        uint e = ord[k] >> 3u;
        uint n = ord[k] & 7u;
        if (e != prev) {
            ib = tb + T_ITEMS + items * ITEM_WORDS;
            T.t[ib] = pc.p[5] + e * pc.p[6];
            T.t[ib + 1u] = 0u;
            T.t[ib + 2u] = k;
            T.t[ib + 3u] = 0u;
            items++;
            prev = e;
            c = 0u;
        }
        for (uint j = c; j < RMAX; j++) T.t[ib + 4u + j] = n;
        c++;
        T.t[ib + 1u] = c;
        for (uint i = 0u; i < TOPK; i++) {
            if (sel[n * TOPK + i] == e) T.t[tb + T_MIX + n * MIXW + 2u + 2u * i] = k;
        }
    }
    T.t[tb + 0u] = pc.p[8];
    T.t[tb + 1u] = items;
    T.t[tb + 2u] = 1u;
    T.t[tb + 4u] = pc.p[9];
    T.t[tb + 5u] = items;
    T.t[tb + 6u] = 1u;
}
"#;

/// Operands of one small kernel at one row count: buffers, the dispatch of
/// pass `i`, the output range compared between standard and variant.
#[derive(Debug)]
pub struct SmallRig {
    /// Kind.
    pub kind: Small,
    /// Live rows.
    pub rows: u32,
    /// Dispatches per pass (the empty probe: many).
    pub repeat: u32,
    ctl: BufferId,
    bufs: [BufferId; 6],
    pc: [u32; crate::device::PC_WORDS],
    grid: [u32; 3],
    /// Output: buffer, first word, words.
    pub out: (BufferId, u64, usize),
    spans: Vec<Span>,
    own: Vec<BufferId>,
}

impl SmallRig {
    /// Allocates and fills the operands of `kind` for `rows` live rows.
    pub fn new(
        gpu: &mut Gpu,
        ledger: &mut Ledger,
        kind: Small,
        shape: &SmallShape,
        rows: u32,
        seed: u64,
    ) -> Result<SmallRig> {
        if !(1..=MAX_STAGE).contains(&rows) {
            return Err(Error::Range("small rig: 1 to 8 rows".into()));
        }
        let mut own = Vec::new();
        let mut mk = |gpu: &mut Gpu, ledger: &mut Ledger, words: u64| -> Result<BufferId> {
            let b = ledger.create(gpu, words.max(4) * 4, true)?;
            own.push(b);
            Ok(b)
        };
        let ctl = mk(gpu, ledger, CTL_WORDS)?;
        let mut rng = Rng(seed);
        let mut pc = [0u32; crate::device::PC_WORDS];
        let (d, st) = (shape.d, shape.streams);
        let r = rows;
        let (bufs, grid, out, spans, repeat) = match kind {
            Small::ReadPair => {
                let n_str = u64::from(r * st * d);
                let work = mk(gpu, ledger, n_str + 2 * u64::from(r * d))?;
                let params = mk(gpu, ledger, 2 * u64::from(st + d))?;
                gpu.write_f32(work, 0, &random_vec(n_str as usize, 2.0, seed))?;
                let mut p = Vec::new();
                for _ in 0..2 {
                    p.extend((0..st).map(|_| 0.3 + 0.2 * rng.unit().abs()));
                    p.extend((0..d).map(|_| 0.5 + 0.5 * rng.unit().abs()));
                }
                gpu.write_f32(params, 0, &p)?;
                let ob0 = n_str as u32;
                let ob1 = ob0 + r * d;
                pc[1] = 0;
                pc[2] = st * d;
                pc[3] = ob0;
                pc[4] = d;
                pc[5] = 0;
                pc[6] = ob1;
                pc[7] = d;
                pc[8] = st + d;
                let spans = vec![
                    Span::read(3, 0, n_str),
                    Span::write(3, u64::from(ob0), u64::from(ob1 + r * d)),
                    Span::read(4, 0, 2 * u64::from(st + d)),
                ];
                (
                    [ctl, work, work, work, params, params],
                    [1, r, 1],
                    (work, u64::from(ob0), (2 * r * d) as usize),
                    spans,
                    1,
                )
            }
            Small::MixNorm => {
                let (l, k) = (shape.latent, shape.top_k);
                let mixw = 2 + 2 * k;
                let slots = r * k;
                let tab = mk(gpu, ledger, u64::from(r * mixw))?;
                let z = mk(gpu, ledger, u64::from(slots * l))?;
                let work = mk(gpu, ledger, 2 * u64::from(r * l))?;
                let params = mk(gpu, ledger, u64::from(1 + l))?;
                let mut t = Vec::new();
                for n in 0..r {
                    t.extend_from_slice(&[k, 0]);
                    for j in 0..k {
                        let w = 0.02 + 0.2 * rng.unit().abs();
                        t.extend_from_slice(&[n * k + (j * 7) % k, w.to_bits()]);
                    }
                }
                gpu.write_u32(tab, 0, &t)?;
                gpu.write_f32(z, 0, &random_vec((slots * l) as usize, 1.0, seed ^ 3))?;
                let mut p = vec![1.0f32];
                p.extend((0..l).map(|_| 0.5 + 0.5 * rng.unit().abs()));
                gpu.write_f32(params, 0, &p)?;
                pc[1] = 0;
                pc[2] = 0;
                pc[3] = 0;
                pc[4] = r * l;
                pc[5] = l;
                pc[6] = 0;
                let spans = vec![
                    Span::read(1, 0, u64::from(r * mixw)),
                    Span::read(2, 0, u64::from(slots * l)),
                    Span::write(3, 0, 2 * u64::from(r * l)),
                    Span::read(4, 0, u64::from(1 + l)),
                ];
                (
                    [ctl, tab, z, work, params, params],
                    [1, r, 1],
                    (work, 0, (2 * r * l) as usize),
                    spans,
                    1,
                )
            }
            Small::Router => {
                let ne = shape.experts;
                let tables = RouterTables {
                    experts: ne,
                    top_k: shape.top_k,
                };
                let logits = mk(gpu, ledger, u64::from(r * ne))?;
                let region = mk(gpu, ledger, u64::from(tables.words()))?;
                let params = mk(gpu, ledger, u64::from(ne))?;
                gpu.write_f32(logits, 0, &random_vec((r * ne) as usize, 3.0, seed))?;
                gpu.write_f32(params, 0, &random_vec(ne as usize, 0.1, seed ^ 9))?;
                pc[1] = 0;
                pc[2] = ne;
                pc[3] = 0;
                pc[4] = 0;
                pc[5] = 1000;
                pc[6] = 835_584;
                pc[7] = 2.5f32.to_bits();
                pc[8] = 64;
                pc[9] = 8;
                pc[10] = 0;
                let spans = vec![
                    Span::read(1, 0, u64::from(r * ne)),
                    Span::write(2, 0, u64::from(tables.words())),
                    Span::read(3, 0, u64::from(ne)),
                ];
                (
                    [ctl, logits, region, params, params, params],
                    [1, 1, 1],
                    (region, 0, tables.words() as usize),
                    spans,
                    1,
                )
            }
            Small::Embed => {
                let vocab = 4096u32;
                let words = d / 2;
                let table = mk(gpu, ledger, u64::from(vocab * words))?;
                let work = mk(gpu, ledger, u64::from(r * st * d))?;
                let params = mk(gpu, ledger, u64::from(r))?;
                let tw: Vec<u32> = (0..vocab * words)
                    .map(|i| i.wrapping_mul(2_654_435_761) & 0x3F7F_3F7F)
                    .collect();
                gpu.write_u32(table, 0, &tw)?;
                let toks: Vec<u32> = (0..r).map(|i| (i * 997 + 13) % vocab).collect();
                gpu.write_u32(params, 0, &toks)?;
                pc[1] = 0;
                pc[2] = st * d;
                pc[3] = 0;
                pc[4] = 0;
                pc[5] = words;
                let spans = vec![
                    Span::read(1, 0, u64::from(vocab * words)),
                    Span::write(3, 0, u64::from(r * st * d)),
                    Span::read(4, 0, u64::from(r)),
                ];
                (
                    [ctl, table, work, work, params, params],
                    [1, r, 1],
                    (work, 0, (r * st * d) as usize),
                    spans,
                    1,
                )
            }
            Small::Empty => {
                let o = mk(gpu, ledger, 4)?;
                let spans = vec![Span::write(3, 0, 1)];
                ([ctl, o, o, o, o, o], [1, 1, 1], (o, 0, 1), spans, 64)
            }
        };
        let units = if kind == Small::Router { 1 } else { r };
        gpu.write_u32(ctl, 0, &[0, 0, 0, 0, units, r, 0, 0])?;
        let mut spans = spans;
        spans.push(Span::read(0, 0, CTL_WORDS));
        Ok(SmallRig {
            kind,
            rows,
            repeat,
            ctl,
            bufs,
            pc,
            grid,
            out,
            spans,
            own,
        })
    }

    /// The steps of a pass (the empty probe: `repeat` dispatches with
    /// barriers), every dispatch checked against the buffers.
    pub fn steps(&self, gpu: &Gpu) -> Result<(Vec<Step>, usize)> {
        let d = Dispatch {
            kernel: 0,
            buffers: self.bufs,
            pc: self.pc,
            grid: self.grid,
        };
        let n = check_spans(gpu, &d, &self.spans, self.kind.name())?;
        let mut steps = Vec::new();
        for i in 0..self.repeat {
            if i > 0 {
                steps.push(Step::Barrier);
            }
            steps.push(Step::Dispatch(d.clone()));
        }
        Ok((steps, n))
    }

    /// Runs one pass and returns the output words (after poisoning them).
    pub fn output(&self, gpu: &mut Gpu, pipes: &[PipelineId]) -> Result<Vec<u32>> {
        let (b, first, n) = self.out;
        gpu.write_u32(b, first, &vec![0x7FC0_0000; n])?;
        let (steps, _) = self.steps(gpu)?;
        crate::variant::rig::submit(gpu, pipes, 1, &mut |_| steps.clone())?;
        gpu.read_u32(b, first, n)
    }

    /// Compares a variant's output with the standard's, bit for bit.
    pub fn check(
        &self,
        gpu: &mut Gpu,
        std_pipes: &[PipelineId],
        var_pipes: &[PipelineId],
    ) -> Result<Check3> {
        let want = self.output(gpu, std_pipes)?;
        let got = self.output(gpu, var_pipes)?;
        let (_, n) = self.steps(gpu)?;
        let f = |v: &[u32]| v.iter().map(|x| f32::from_bits(*x)).collect::<Vec<_>>();
        // Words (tables) compared as bits; poison never survives in either.
        let mut c = compare_bits(&f(&got), &f(&want), n);
        c.bit_equal = got.iter().zip(&want).filter(|(a, b)| a == b).count();
        c.ok = got.len() == want.len() && c.bit_equal == got.len();
        Ok(c)
    }

    /// Releases the buffers.
    pub fn free(self, gpu: &mut Gpu, ledger: &mut Ledger) {
        let _ = self.ctl;
        for b in self.own {
            ledger.destroy(gpu, b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_small_kernel_generates() {
        for kind in Small::ALL {
            for (_, generated) in kind.variants() {
                let k = kernel(kind, generated, &SmallShape::NANO).unwrap();
                assert!(k.glsl.contains(&k.id), "{}", kind.name());
            }
        }
    }
}
