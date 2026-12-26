//! Convolution and preparation of the GDP projections in one pass.
//!
//! The row kernel of the convolution writes every convolved value only for
//! the preparation ([`super::GdpPackKey`]) to read it again. Here a
//! workgroup owns one head over a block of rows: it reads the raw values
//! once, keeps the window in registers and writes the prepared values in
//! place. The raw rows before a block come from the edge copy of
//! [`crate::prefill::gdpconv::ConvParKey`], so all blocks run side by side. Every
//! operation and every order of sums is that of the two kernels it replaces;
//! the state kernel reads the same bits.
//!
//! Push constants: those of the convolution (p1 projection base, p2 stride,
//! p3 taps, p4/p5 slots, p6 snapshot table, p7 window, p8 edges, p11 rows)
//! and p9, the parameter base of the layer.
use super::{hexdef, offsets};
use crate::device::{Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::kernelgen::{def, header};
use crate::kernels::Kernels;
use crate::prefill::gdpconv::{ConvParKey, ConvParPlan, ConvStages};
use crate::prefill::ops::PfCost;
use moe_twin::trunk::GdpShape;
use std::fmt::Write as _;

/// Rows per block and per pass of the kernel's loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FoldPlan {
    /// Rows per workgroup (a multiple of `batch`, at most 64).
    pub block: u32,
    /// Rows held in registers at once (2 or 4).
    pub batch: u32,
}

impl FoldPlan {
    /// The plan of the prefill path.
    pub const DEFAULT: FoldPlan = FoldPlan {
        block: 64,
        batch: 4,
    };

    fn check(&self, s: &GdpShape) -> Result<()> {
        if *s != GdpShape::NANO
            || !matches!(self.batch, 2 | 4)
            || !matches!(self.block, 16 | 32 | 64)
        {
            return Err(Error::Plan(format!(
                "folded GDP preparation: {self:?} does not fit {s:?}"
            )));
        }
        Ok(())
    }

    /// Unique text form: the cache key.
    pub fn id(&self, s: &GdpShape) -> String {
        format!(
            "pf-gdp-fold/h{}-k{}-v{}-j{}-t{}/b{}r{}",
            s.heads, s.key_dim, s.value_dim, s.steps, s.taps, self.block, self.batch
        )
    }

    /// The edge copy that feeds the kernel.
    pub fn edge(&self, s: &GdpShape) -> ConvParKey {
        ConvParKey {
            channels: s.channels(),
            taps: s.taps,
            plan: ConvParPlan {
                block: self.block,
                lanes: 64,
            },
            edge: true,
        }
    }
}

/// `((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7))`: three levels of the
/// pairwise tree over 64 lanes at once.
fn tree(out: &mut String, at: &dyn Fn(u32) -> String) {
    for i in 0..4 {
        let _ = writeln!(out, "precise vec4 e{i}={}+{};", at(i), at(i + 4));
    }
    out.push_str("precise vec4 d0=e0+e2; precise vec4 d1=e1+e3; precise vec4 sum=d0+d1;\n");
}

/// Identifier and GLSL.
pub fn source(s: &GdpShape, plan: FoldPlan) -> Result<(String, String)> {
    plan.check(s)?;
    let id = plan.id(s);
    let r = plan.batch;
    let mut o = header(64, true, &id);
    offsets(&mut o, s);
    hexdef(&mut o, "M_KEY_EPS", moe_twin::trunk::GDP_KEY_EPS);
    hexdef(&mut o, "M_INV_SQRT_DK", 1.0 / (s.key_dim as f32).sqrt());
    def(&mut o, "CONV_CH", s.channels());
    def(&mut o, "BLOCK", plan.block);
    def(&mut o, "RB", r);
    o.push_str(&crate::mathfn::glsl());
    o.push_str(
        r#"
layout(std430, set = 0, binding = 1) buffer B1 { float s[]; } S;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
shared vec4 sa[RB * 64u];
shared vec4 sb[RB * 8u];
shared vec4 sc[RB];
// Lane-major place of a column, four lanes per state row.
uint place(uint c) { return (c & 3u) * 32u + (c >> 2u); }
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint h = gl_WorkGroupID.x;
    uint b = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint rows = pc.p[11];
    uint n0 = b * BLOCK;
    if (n0 >= rows) return;
    uint snaps = P.p[pc.p[6]];
    uint edge = pc.p[8] + b * 3u * CONV_CH;
"#,
    );
    // Channels of a lane: two of each key, two of the query, one of each value.
    let name = |c: u32| match c {
        0..6 => format!("OFF_K+(h*NJ+{}u)*DK+lane+{}u", c / 2, 64 * (c % 2)),
        6 | 7 => format!("h*DK+lane+{}u", 64 * (c - 6)),
        _ => format!("OFF_V+(h*NJ+{}u)*DV+lane", c - 8),
    };
    for c in 0..11 {
        let _ = writeln!(o, "uint c{c}={};", name(c));
        let _ = writeln!(
            o,
            "vec4 t{c}=vec4(PF(pc.p[3]+c{c}*4u),PF(pc.p[3]+c{c}*4u+1u),PF(pc.p[3]+c{c}*4u+2u),PF(pc.p[3]+c{c}*4u+3u));"
        );
        for j in 0..3 {
            let _ = writeln!(o, "float a{c}_{j}=F.f[edge+{j}u*CONV_CH+c{c}];");
        }
    }
    o.push_str("for(uint g=0u;g<BLOCK;g+=RB){\nuint n=n0+g;\nif(n>=rows)break;\n");
    for q in 0..r {
        let _ = writeln!(
            o,
            "uint y{q}=pc.p[1]+min(n+{q}u,rows-1u)*pc.p[2]; bool on{q}=n+{q}u<rows;"
        );
    }
    for q in 0..r {
        for c in 0..11 {
            let _ = writeln!(o, "float a{c}_{}=F.f[y{q}+c{c}];", q + 3);
        }
        let _ = writeln!(o, "float g{q}=F.f[y{q}+OFF_GATE+h*DV+lane];");
    }
    for q in 0..r {
        for c in 0..11 {
            let _ = writeln!(
                o,
                "precise float s{c}_{q}=0.0; {{ precise float p0=t{c}.x*a{c}_{q}; s{c}_{q}+=p0; precise float p1=t{c}.y*a{c}_{}; s{c}_{q}+=p1; precise float p2=t{c}.z*a{c}_{}; s{c}_{q}+=p2; precise float p3=t{c}.w*a{c}_{}; s{c}_{q}+=p3; }}\nfloat v{c}_{q}=det_silu(s{c}_{q});",
                q + 1,
                q + 2,
                q + 3
            );
        }
        let _ = writeln!(
            o,
            "{{ precise vec4 u0=vec4(v0_{q},v2_{q},v4_{q},v6_{q}); precise vec4 u1=vec4(v1_{q},v3_{q},v5_{q},v7_{q}); precise vec4 q0=u0*u0; precise vec4 q1=u1*u1; precise vec4 q2=q0+q1; sa[{q}u*64u+lane]=q2; }}"
        );
    }
    // Other lanes write the keys this one has read, at the places `place` gives them: the first
    // barrier releases the buffer and the last one acquires it.
    o.push_str(
        "groupMemoryBarrier();\nbarrier();\nif(lane<RB*8u){ uint m=(lane>>3u)*64u+(lane&7u);\n",
    );
    tree(&mut o, &|i| format!("sa[m+{}u]", 8 * i));
    o.push_str("sb[lane]=sum; }\nbarrier();\nif(lane<RB){ uint m=lane*8u;\n");
    tree(&mut o, &|i| format!("sb[m+{i}u]"));
    o.push_str(
        r#"precise vec4 t=sum+vec4(M_KEY_EPS);
precise float nq=det_rsqrt(t.w)*M_INV_SQRT_DK;
sc[lane]=vec4(det_rsqrt(t.x),det_rsqrt(t.y),det_rsqrt(t.z),nq);
}
barrier();
groupMemoryBarrier();
"#,
    );
    for q in 0..r {
        let _ = writeln!(o, "if(on{q}){{ vec4 k=sc[{q}];");
        for c in 0..8 {
            // `place` moves a column inside its vector of DK values.
            let base = name(c).replace("+lane", "").replace("+0u", "");
            let base = if c % 2 == 1 {
                base.trim_end_matches("+64u").to_string()
            } else {
                base
            };
            let _ = writeln!(
                o,
                "{{ precise float z=v{c}_{q}*k.{}; F.f[y{q}+{base}+place(lane+{}u)]=z; }}",
                ["x", "y", "z", "w"][c as usize / 2],
                64 * (c % 2)
            );
        }
        for c in 8..11 {
            let _ = writeln!(o, "F.f[y{q}+c{c}]=v{c}_{q};");
        }
        let _ = writeln!(
            o,
            "F.f[y{q}+OFF_GATE+h*DV+lane]=det_silu(g{q});
if(lane<NJ){{ uint w=y{q}+OFF_BETA+h*NJ+lane; F.f[w]=det_sigmoid(F.f[w]);
if(lane==0u){{ precise float da=F.f[y{q}+OFF_DECAY+h]+PF(pc.p[9]+NHEADS+h); precise float ga=PF(pc.p[9]+h)*det_softplus(da); F.f[y{q}+OFF_DECAY+h]=det_exp(ga); }} }}
}}"
        );
    }
    // The window after a row, for the snapshots and the end of the chunk.
    o.push_str("for(uint i=0u;i<=snaps;i++){\nuint at=i<snaps?P.p[pc.p[6]+1u+2u*i]:rows-1u;\nif(at<n||at>=n+RB)continue;\nuint d=(i<snaps?P.p[pc.p[6]+2u+2u*i]:pc.p[5])+pc.p[7];\n");
    for q in 0..r {
        let _ = writeln!(o, "if(at==n+{q}u){{");
        for c in 0..11 {
            for j in 0..3 {
                let _ = write!(o, "S.s[d+c{c}*3u+{j}u]=a{c}_{};", q + 1 + j);
            }
        }
        o.push_str("}\n");
    }
    o.push_str("}\n");
    for c in 0..11 {
        for j in 0..3 {
            let _ = write!(o, "a{c}_{j}=a{c}_{};", j + r);
        }
        o.push('\n');
    }
    o.push_str("}\n}\n");
    Ok((id, o))
}

/// Push constants of both dispatches.
pub fn constants(at: &ConvStages, params: u32) -> [u32; PC_WORDS] {
    let mut pc = [0u32; PC_WORDS];
    pc[1] = at.proj.0;
    pc[2] = at.proj.1;
    pc[3] = at.taps;
    pc[4] = at.src_slot;
    pc[5] = at.dst_slot;
    pc[6] = at.snap_base;
    pc[7] = at.window;
    pc[8] = at.edge.0;
    pc[9] = params;
    pc[11] = at.rows;
    pc
}

/// The two stages: edges, then convolution with preparation.
#[allow(clippy::too_many_arguments)]
pub fn pieces(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    label: &str,
    shape: GdpShape,
    plan: FoldPlan,
    at: &ConvStages,
    params: u32,
    cost: &PfCost,
    half: bool,
) -> Result<Vec<crate::prefill::ops::Piece>> {
    use crate::prefill::ops::{Cut, Live, Piece, pipeline, work};
    let edge = plan.edge(&shape);
    if edge.plan.edge_words(&shape, at.rows) > at.edge.1 {
        return Err(Error::Plan("GDP edges exceed their region".into()));
    }
    let pc = constants(at, params);
    let buffers = [at.pool, at.work, at.work, at.params, at.params];
    let blocks = edge.plan.blocks(at.rows);
    use crate::prefill::half;
    let copy = if half {
        half::pipeline(gpu, kernels, format_args!("{edge:?}"), || {
            half::edge((edge.id(), edge.glsl()?))
        })?
    } else {
        pipeline(gpu, kernels, &crate::prefill::kern::PfKey::ConvPar(edge))?
    };
    let id = plan.id(&shape);
    let main = match gpu.known_pipeline(&id) {
        _ if half => half::pipeline(gpu, kernels, format_args!("{plan:?}"), || {
            half::fold(source(&shape, plan)?, &shape, plan.batch)
        })?,
        Some(p) => p,
        None => {
            let spirv = kernels.compiler.spirv(&source(&shape, plan)?.1)?;
            gpu.pipeline(&id, &spirv)?
        }
    };
    let ch = f64::from(shape.channels());
    let words = if half {
        half::gdp_words(&shape)
    } else {
        shape.proj_rows()
    };
    let wide = f64::from(words) * f64::from(plan.block);
    let stage = |name: &str, pipe, x, bytes| Piece {
        cut: Cut::Units,
        ..Piece::plain(
            work(
                format!("{label} {name}"),
                pipe,
                buffers,
                pc,
                x,
                blocks,
                cost.bytes(bytes) + 1e-7,
                true,
            ),
            Live::Fixed(blocks),
        )
    };
    Ok(vec![
        stage("convolution edges", copy, edge.x_groups(), ch * 24.0),
        stage("convolution pack", main, shape.heads, wide * 8.0),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_and_edges() {
        let s = GdpShape::NANO;
        let plan = FoldPlan::DEFAULT;
        let (id, g) = source(&s, plan).unwrap();
        assert!(id == plan.id(&s) && g.contains(&id));
        // Every channel of a head is read once per row: 64 lanes of 11.
        assert_eq!(s.channels(), s.heads * 64 * 11);
        assert_eq!(plan.edge(&s).plan.blocks(8192), 128);
        let small = GdpShape { heads: 8, ..s };
        assert!(source(&small, plan).is_err());
        assert!(source(&s, FoldPlan { batch: 3, ..plan }).is_err());
    }
}
