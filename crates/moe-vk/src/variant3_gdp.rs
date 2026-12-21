//! Third-round variants of the fixed part of the GDP mixer: the stream read
//! (RMSNorm of the residual streams, one workgroup per row) and the state
//! step (per head: key and query norms, decay, Householder steps on the
//! state matrix, read-out, gate, per-head norm). Both run on few
//! workgroups, so their time is latency, not bandwidth: the standard
//! kernels walk their vectors in loops whose every iteration waits for its
//! loads (the read: 48 positions per lane; the state step: 32 vector
//! columns per sweep, four sweeps, each re-reading the state row from
//! memory).
//!
//! Every variant keeps the order of operations of the standard kernel
//! ([`crate::trunkgen::TrunkKey::Read`], [`crate::trunkgen::TrunkKey::GdpState`])
//! and so its bits (checked against [`moe_twin::trunk::read_ref`] and
//! [`moe_twin::trunk::gdp_state_ref`]). What changes:
//!
//! * `read-pre`: the position loop unrolled in the source, the loads of a
//!   batch of positions issued together, the mixes kept in registers instead
//!   of being stored and read back;
//! * `read-pre-shfl`: as `read-pre`, the tree by subgroup shuffles;
//! * `state-reg`: the lane's state row (128 values) loaded once into
//!   registers with all loads in flight, the normalized keys and the query
//!   computed once per row into shared memory (the same products the
//!   standard kernel recomputes at every use), the per-row inputs loaded
//!   before the sweeps, all loops unrolled in the source; a row whose
//!   parent is the previous row of the pass keeps the state in registers;
//! * `state-lds`: the head's state (32 KiB) copied into shared memory with
//!   whole-wave contiguous loads and written back the same way;
//! * `state-reg-shfl`: `state-reg` with the trees by subgroup shuffles.
//!
//! Bindings and push constants are those of the standard kernels.

use crate::error::{Error, Result};
use crate::kernelgen::stage_ok;
use crate::trunkgen::{GdpStateKey, TrunkKey};
use crate::variant::rig::KernelSrc;
use moe_twin::trunk::{GDP_KEY_EPS, GdpShape, READ_LS, gdp_state_local_size};
use std::fmt::Write as _;

/// Positions per batch of loads in the read variants.
const READ_BATCH: u32 = 16;

/// A read variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReadV {
    /// The standard kernel.
    Std,
    /// Unrolled, loads in batches, mixes in registers.
    Pre {
        /// Tree by subgroup shuffles.
        shuffle: bool,
    },
}

impl ReadV {
    /// The variants of the search, standard first.
    pub fn catalogue() -> Vec<(&'static str, ReadV)> {
        vec![
            ("std", ReadV::Std),
            ("read-pre", ReadV::Pre { shuffle: false }),
            ("read-pre-shfl", ReadV::Pre { shuffle: true }),
        ]
    }
}

/// A state variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StateV {
    /// The standard kernel.
    Std,
    /// Generated.
    Gen {
        /// State in shared memory instead of registers.
        lds: bool,
        /// Trees by subgroup shuffles.
        shuffle: bool,
    },
}

impl StateV {
    /// The variants of the search, standard first.
    pub fn catalogue() -> Vec<(&'static str, StateV)> {
        vec![
            ("std", StateV::Std),
            (
                "state-reg",
                StateV::Gen {
                    lds: false,
                    shuffle: false,
                },
            ),
            (
                "state-lds",
                StateV::Gen {
                    lds: true,
                    shuffle: false,
                },
            ),
            (
                "state-reg-shfl",
                StateV::Gen {
                    lds: false,
                    shuffle: true,
                },
            ),
        ]
    }
}

pub(crate) fn hexdef(s: &mut String, name: &str, value: f32) {
    let _ = writeln!(
        s,
        "#define {name} uintBitsToFloat(0x{:08x}u)",
        value.to_bits()
    );
}

pub(crate) fn common_head(id: &str, ls: u32, shuffle: bool) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "#version 450");
    if shuffle {
        let _ = writeln!(s, "#extension GL_KHR_shader_subgroup_basic : require");
        let _ = writeln!(
            s,
            "#extension GL_KHR_shader_subgroup_shuffle_relative : require"
        );
    }
    let _ = writeln!(s, "// generated kernel: {id}");
    let _ = writeln!(s, "#define LS {ls}");
    s.push_str(
        r#"#define PREC precise
layout(local_size_x = LS) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
layout(std430, set = 0, binding = 0) readonly buffer B0 { uint c[]; } CTL;
#define SLOT (pc.p[0] * 8u)
#define FIRST CTL.c[SLOT + 3u]
#define LIVE CTL.c[SLOT + 5u]
"#,
    );
    s
}

/// Tree over the `LS` lanes of the values `v{e}` (`count` of them): lane
/// `l < s` adds lane `l + s` for `s = LS/2 .. 1`; afterwards every lane
/// holds the totals in `v{e}` (read back from `buf[e * LS]`).
pub(crate) fn tree(s: &mut String, vals: &[String], buf: &str, shuffle: bool) {
    let n = vals.len();
    if shuffle {
        let _ = writeln!(s, "    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {{");
        let _ = writeln!(s, "        if (st < gl_SubgroupSize) {{");
        for v in vals {
            let _ = writeln!(
                s,
                "            {{ float o = subgroupShuffleDown({v}, st); if (lane < st) {{ PREC float z = {v} + o; {v} = z; }} }}"
            );
        }
        let _ = writeln!(s, "            continue;\n        }}");
        let _ = writeln!(s, "        barrier();");
        for (e, v) in vals.iter().enumerate() {
            let _ = writeln!(s, "        {buf}[{e}u * LS + lane] = {v};");
        }
        let _ = writeln!(s, "        barrier();");
        let _ = writeln!(s, "        if (lane < st) {{");
        for (e, v) in vals.iter().enumerate() {
            let _ = writeln!(
                s,
                "            {{ PREC float z = {v} + {buf}[{e}u * LS + lane + st]; {v} = z; }}"
            );
        }
        let _ = writeln!(s, "        }}\n    }}");
        let _ = writeln!(s, "    barrier();");
        let _ = writeln!(s, "    if (lane == 0u) {{");
        for (e, v) in vals.iter().enumerate() {
            let _ = writeln!(s, "        {buf}[{e}u * LS] = {v};");
        }
        let _ = writeln!(s, "    }}\n    barrier();");
    } else {
        let _ = writeln!(s, "    barrier();");
        for (e, v) in vals.iter().enumerate() {
            let _ = writeln!(s, "    {buf}[{e}u * LS + lane] = {v};");
        }
        let _ = writeln!(s, "    barrier();");
        let _ = writeln!(
            s,
            "    for (uint st = LS >> 1u; st > 0u; st >>= 1u) {{\n        if (lane < st) {{"
        );
        for e in 0..n {
            let _ = writeln!(
                s,
                "            {buf}[{e}u * LS + lane] += {buf}[{e}u * LS + lane + st];"
            );
        }
        let _ = writeln!(s, "        }}\n        barrier();\n    }}");
    }
    for (e, v) in vals.iter().enumerate() {
        let _ = writeln!(s, "    {v} = {buf}[{e}u * LS];");
    }
}

/// The kernel of a read variant (`d` a multiple of 64, `streams` 1..=8).
pub fn read_kernel(v: ReadV, d: u32, streams: u32, eps: f32) -> Result<KernelSrc> {
    let std_key = TrunkKey::Read {
        d,
        streams,
        eps_bits: eps.to_bits(),
    };
    let ReadV::Pre { shuffle } = v else {
        return Ok(KernelSrc {
            id: std_key.id(),
            glsl: std_key.glsl()?,
        });
    };
    let ls = READ_LS;
    if d == 0 || !d.is_multiple_of(ls) || !(1..=8).contains(&streams) {
        return Err(Error::Plan(format!(
            "read variant: width {d} must be a multiple of {ls}, streams {streams} in 1..=8"
        )));
    }
    let id = format!(
        "variant3/read/d{d}-s{streams}-e{:08x}/ls{ls}/pre{}",
        eps.to_bits(),
        if shuffle { "-shfl" } else { "" }
    );
    let mut s = common_head(&id, ls, shuffle);
    let _ = writeln!(s, "#define DMODEL {d}");
    let _ = writeln!(s, "#define NSTREAMS {streams}");
    hexdef(&mut s, "M_EPS", eps);
    hexdef(&mut s, "M_INV_D", 1.0 / d as f32);
    s.push_str(&crate::mathfn::glsl());
    s.push_str(
        r#"
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
shared float sh[LS];

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint row = FIRST + gl_WorkGroupID.y;
    uint xb = pc.p[1] + row * pc.p[2] + lane;
    uint ob = pc.p[3] + row * pc.p[4] + lane;
"#,
    );
    for st in 0..streams {
        let _ = writeln!(s, "    float fac{st} = PF(pc.p[5] + {st}u);");
    }
    let _ = writeln!(s, "    PREC float acc = 0.0;");
    let nt = d / ls;
    let mut t0 = 0;
    while t0 < nt {
        let t1 = (t0 + READ_BATCH).min(nt);
        for t in t0..t1 {
            for st in 0..streams {
                let _ = writeln!(s, "    float x{t}_{st} = F.f[xb + {}u];", st * d + t * ls);
            }
        }
        for t in t0..t1 {
            let _ = writeln!(s, "    PREC float m{t} = 0.0;");
            for st in 0..streams {
                let _ = writeln!(
                    s,
                    "    {{ PREC float t = fac{st} * x{t}_{st}; m{t} += t; }}"
                );
            }
            let _ = writeln!(s, "    {{ PREC float sq = m{t} * m{t}; acc += sq; }}");
        }
        t0 = t1;
    }
    tree(&mut s, &["acc".to_string()], "sh", shuffle);
    s.push_str(
        "    PREC float mean = acc * M_INV_D;\n    PREC float ms = mean + M_EPS;\n    float scale = det_rsqrt(ms);\n",
    );
    let mut t0 = 0;
    while t0 < nt {
        let t1 = (t0 + READ_BATCH).min(nt);
        for t in t0..t1 {
            let _ = writeln!(
                s,
                "    float g{t} = PF(pc.p[5] + NSTREAMS + lane + {}u);",
                t * ls
            );
        }
        for t in t0..t1 {
            let _ = writeln!(
                s,
                "    {{ PREC float v = m{t} * scale; PREC float o = v * g{t}; F.f[ob + {}u] = o; }}",
                t * ls
            );
        }
        t0 = t1;
    }
    s.push_str("}\n");
    Ok(KernelSrc { id, glsl: s })
}

/// Statements copying `total` vectors between a head's state in memory and
/// shared memory, `ls` lanes, unrolled so that all loads are in flight
/// together. `pat` uses `{e}` (vector index), `{r}` (state row) and `{c}`
/// (vector column), each an expression in `lane`.
fn copy_lines(total: u32, ls: u32, pat: &str) -> Vec<String> {
    let mut out = Vec::new();
    if total.is_multiple_of(ls) {
        for i in 0..total / ls {
            let e = format!("(lane + {}u)", i * ls);
            let r = format!("({e} / DK4)");
            let c = format!("({e} - {r} * DK4)");
            out.push(pat.replace("{e}", &e).replace("{r}", &r).replace("{c}", &c));
        }
    } else {
        out.push("for (uint ee = lane; ee < DV * DK4; ee += LS) {".into());
        out.push(
            pat.replace("{e}", "ee")
                .replace("{r}", "(ee / DK4)")
                .replace("{c}", "(ee - (ee / DK4) * DK4)"),
        );
        out.push("}".into());
    }
    out
}

/// Shared memory of a state variant (bytes), to compare with the device's
/// limit (the state in shared memory needs about 36 KiB in the model's
/// shape).
pub fn state_shared_bytes(v: StateV, shape: &GdpShape) -> u32 {
    let ls = gdp_state_local_size(shape.value_dim);
    let dk4 = shape.key_dim / 4;
    let base = ls * (shape.steps + 1) * 4 + ls * 4;
    match v {
        StateV::Std => base,
        StateV::Gen { lds, .. } => {
            base + (shape.steps + 1) * dk4 * 16
                + if lds {
                    shape.value_dim * (dk4 + 1) * 16
                } else {
                    0
                }
        }
    }
}

/// The kernel of a state variant.
pub fn state_kernel(v: StateV, shape: &GdpShape, eps: f32, rows: u32) -> Result<KernelSrc> {
    stage_ok(rows)?;
    let key = TrunkKey::GdpState(GdpStateKey {
        heads: shape.heads,
        key_dim: shape.key_dim,
        value_dim: shape.value_dim,
        steps: shape.steps,
        eps_bits: eps.to_bits(),
        rows,
    });
    let StateV::Gen { lds, shuffle } = v else {
        return Ok(KernelSrc {
            id: key.id(),
            glsl: key.glsl()?,
        });
    };
    // Checks of the standard kernel.
    key.glsl()?;
    let ls = gdp_state_local_size(shape.value_dim);
    let (h, dk, dv, nj) = (shape.heads, shape.key_dim, shape.value_dim, shape.steps);
    let dk4 = dk / 4;
    if !dk.is_multiple_of(4) || dk4 == 0 || dk4 > 64 {
        return Err(Error::Plan(format!(
            "state variant: key width {dk} (multiple of 4, at most 256)"
        )));
    }
    let channels = h * dk * (1 + nj) + h * nj * dv;
    let id = format!(
        "variant3/gdp-state/h{h}-k{dk}-v{dv}-j{nj}-e{:08x}/r{rows}/{}{}",
        eps.to_bits(),
        if lds { "lds" } else { "reg" },
        if shuffle { "-shfl" } else { "" }
    );
    let mut s = common_head(&id, ls, shuffle);
    for (name, val) in [
        ("R", rows),
        ("NHEADS", h),
        ("DK", dk),
        ("DK4", dk4),
        ("DV", dv),
        ("NJ", nj),
        ("RT_WORDS", crate::trunkgen::RT_WORDS),
        ("OFF_K", h * dk),
        ("OFF_V", h * dk * (1 + nj)),
        ("OFF_GATE", channels),
        ("OFF_DECAY", channels + h * dv),
        ("OFF_BETA", channels + h * dv + h),
        ("ZST", dk4 + 1),
    ] {
        let _ = writeln!(s, "#define {name} {val}");
    }
    hexdef(&mut s, "M_EPS", eps);
    hexdef(&mut s, "M_KEY_EPS", GDP_KEY_EPS);
    hexdef(&mut s, "M_INV_DV", 1.0 / dv as f32);
    hexdef(&mut s, "M_INV_SQRT_DK", 1.0 / (dk as f32).sqrt());
    s.push_str(&crate::mathfn::glsl());
    let _ = writeln!(
        s,
        "layout(std430, set = 0, binding = 1) {}buffer B1 {{ vec4 z[]; }} SV;",
        if lds { "coherent " } else { "" }
    );
    s.push_str(
        r#"layout(std430, set = 0, binding = 2) readonly buffer B2 { vec4 x[]; } XV;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])

shared float sa[LS * (NJ + 1)];
shared float sc[LS];
shared vec4 khs[(NJ + 1) * DK4];
"#,
    );
    if lds {
        s.push_str("shared vec4 zsh[DV * ZST];\n");
    }
    s.push_str(
        r#"
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint h = FIRST + gl_WorkGroupID.y;
    uint m = max(LIVE, 1u);
    uint prev_dst = 0xFFFFFFFFu;
"#,
    );
    if !lds {
        for c in 0..dk4 {
            let _ = writeln!(s, "    vec4 z{c} = vec4(0.0);");
        }
    }
    s.push_str(
        r#"    for (uint n = 0u; n < R; n++) {
        // Rows past the live ones neither read nor write state nor output.
        if (n >= m) break;
        bool on = lane < DV;
        uint yb = pc.p[1] + min(n, m - 1u) * pc.p[2];
        uint qb = yb + h * DK;
        uint kb = yb + OFF_K + h * NJ * DK;
"#,
    );
    // Sums of squares of the keys and the query (as the standard kernel).
    for j in 0..=nj {
        let b = if j < nj {
            format!("kb + {}u", j * dk)
        } else {
            "qb".to_string()
        };
        let _ = writeln!(
            s,
            "        PREC float a{j} = 0.0;\n        for (uint i = lane; i < DK; i += LS) {{ float v = F.f[{b} + i]; PREC float sq = v * v; a{j} += sq; }}"
        );
    }
    let vals: Vec<String> = (0..=nj).map(|j| format!("a{j}")).collect();
    let mut t = String::new();
    tree(&mut t, &vals, "sa", shuffle);
    for line in t.lines() {
        let _ = writeln!(s, "    {line}");
    }
    for j in 0..nj {
        let _ = writeln!(
            s,
            "        PREC float tk{j} = a{j} + M_KEY_EPS;\n        float nk{j} = det_rsqrt(tk{j});"
        );
    }
    let _ = writeln!(
        s,
        "        PREC float tq = a{nj} + M_KEY_EPS;\n        PREC float nq = det_rsqrt(tq) * M_INV_SQRT_DK;"
    );
    // Normalized keys and query, once per row (the products the standard
    // kernel forms at every use).
    s.push_str("        barrier();\n");
    s.push_str(
        "        for (uint e = lane; e < (NJ + 1u) * DK4; e += LS) {\n            uint j = e / DK4;\n            uint c = e - j * DK4;\n            float fj = nq;\n",
    );
    for j in 0..nj {
        let _ = writeln!(s, "            if (j == {j}u) fj = nk{j};");
    }
    s.push_str(
        "            vec4 src = j < NJ ? XV.x[(kb >> 2u) + j * DK4 + c] : XV.x[(qb >> 2u) + c];\n            PREC vec4 kh = src * vec4(fj);\n            khs[e] = kh;\n        }\n        barrier();\n",
    );
    s.push_str(
        r#"        uint rb = pc.p[4] + n * RT_WORDS;
        uint src_slot = P.p[rb + 1u];
        uint dst_slot = P.p[rb + 2u];
        bool keep = n > 0u && src_slot == prev_dst;
        prev_dst = dst_slot;
"#,
    );
    if lds {
        // Whole-wave contiguous copies of the head's state matrix.
        s.push_str(
            "        uint hs = (src_slot + pc.p[5] + h * DV * DK) >> 2u;\n        uint hd = (dst_slot + pc.p[5] + h * DV * DK) >> 2u;\n        if (!keep) {\n            memoryBarrierBuffer();\n            barrier();\n",
        );
        for line in copy_lines(dv * dk4, ls, "zsh[{r} * ZST + {c}] = SV.z[hs + {e}];") {
            let _ = writeln!(s, "            {line}");
        }
        s.push_str("        }\n        barrier();\n");
    } else {
        s.push_str(
            "        uint zo = pc.p[5] + (h * DV + lane) * DK;\n        uint zs = (src_slot + zo) >> 2u;\n        uint zd = (dst_slot + zo) >> 2u;\n",
        );
    }
    s.push_str("        float gated = 0.0;\n        if (on) {\n");
    if !lds {
        s.push_str("            if (!keep) {\n");
        for c in 0..dk4 {
            let _ = writeln!(s, "                z{c} = SV.z[zs + {c}u];");
        }
        s.push_str("            }\n");
    }
    s.push_str(
        r#"            PREC float da = F.f[yb + OFF_DECAY + h] + PF(pc.p[3] + NHEADS + h);
            PREC float ga = PF(pc.p[3] + h) * det_softplus(da);
            float gamma = det_exp(ga);
            float gsil = det_silu(F.f[yb + OFF_GATE + h * DV + lane]);
"#,
    );
    for p in 0..nj {
        let _ = writeln!(
            s,
            "            float beta{p} = det_sigmoid(F.f[yb + OFF_BETA + h * NJ + {p}u]);\n            float vv{p} = F.f[yb + OFF_V + (h * NJ + {p}u) * DV + lane];\n            float coef{p} = 0.0;"
        );
    }
    let zref = |c: u32| -> String {
        if lds {
            format!("zsh[lane * ZST + {c}u]")
        } else {
            format!("z{c}")
        }
    };
    for p in 0..=nj {
        let _ = writeln!(
            s,
            "            {{\n                PREC vec4 a4 = vec4(0.0);"
        );
        for c in 0..dk4 {
            let _ = writeln!(
                s,
                "                {{ PREC vec4 zv = vec4(gamma) * {};",
                zref(c)
            );
            for j in 0..p {
                let _ = writeln!(
                    s,
                    "                  {{ PREC vec4 up = vec4(coef{j}) * khs[{}u]; zv += up; }}",
                    j * dk4 + c
                );
            }
            if p < nj {
                let _ = writeln!(
                    s,
                    "                  {{ PREC vec4 t = zv * khs[{}u]; a4 += t; }} }}",
                    p * dk4 + c
                );
            } else {
                if lds {
                    let _ = writeln!(s, "                  zsh[lane * ZST + {c}u] = zv;");
                } else {
                    let _ = writeln!(s, "                  z{c} = zv; SV.z[zd + {c}u] = zv;");
                }
                let _ = writeln!(
                    s,
                    "                  {{ PREC vec4 t = zv * khs[{}u]; a4 += t; }} }}",
                    nj * dk4 + c
                );
            }
        }
        s.push_str(
            "                PREC float s01 = a4.x + a4.y;\n                PREC float s23 = a4.z + a4.w;\n                PREC float dt = s01 + s23;\n",
        );
        if p < nj {
            let _ = writeln!(
                s,
                "                PREC float e = vv{p} - dt;\n                PREC float cf = beta{p} * e;\n                coef{p} = cf;\n            }}"
            );
        } else {
            s.push_str(
                "                PREC float g = dt * gsil;\n                gated = g;\n            }\n",
            );
        }
    }
    s.push_str("        }\n");
    if lds {
        s.push_str("        barrier();\n");
        for line in copy_lines(dv * dk4, ls, "SV.z[hd + {e}] = zsh[{r} * ZST + {c}];") {
            let _ = writeln!(s, "        {line}");
        }
    }
    s.push_str("        PREC float gsq = gated * gated;\n");
    let mut t = String::new();
    tree(&mut t, &["gsq".to_string()], "sc", shuffle);
    for line in t.lines() {
        let _ = writeln!(s, "    {line}");
    }
    s.push_str(
        r#"        PREC float mean = gsq * M_INV_DV;
        PREC float ms = mean + M_EPS;
        float scale = det_rsqrt(ms);
        if (on) {
            PREC float o1 = gated * scale;
            PREC float o2 = o1 * PF(pc.p[3] + 2u * NHEADS + h * DV + lane);
            F.f[pc.p[6] + n * pc.p[7] + h * DV + lane] = o2;
        }
    }
}
"#,
    );
    let _ = ls;
    Ok(KernelSrc { id, glsl: s })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_gdp_variant_generates() {
        let shape = GdpShape::NANO;
        for (_, v) in ReadV::catalogue() {
            let k = read_kernel(v, 3072, 3, 1e-5).unwrap();
            assert!(k.glsl.contains(&k.id));
        }
        for (_, v) in StateV::catalogue() {
            for r in [1, 2, 4, 8] {
                let k = state_kernel(v, &shape, 1e-5, r).unwrap();
                assert!(k.glsl.contains(&k.id));
            }
        }
        assert!(read_kernel(ReadV::Pre { shuffle: false }, 100, 3, 1e-5).is_err());
    }
}
