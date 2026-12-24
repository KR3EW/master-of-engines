//! One launch for shortcut gate, latent projection and GDP input including
//! convolution. Each strip owns independent ranges in all three matrices.
use crate::{
    Error, Gpu, Kernels, Result,
    kernelgen::{RowPlan, WeightFormat},
    requires::Requires,
    seq::Stage,
    trunk::CountSources,
    trunkgen,
    variant::rig::KernelSrc,
};
use std::fmt::Write;

/// Two outputs per lane, four live rows, 64 lanes of partial sums.
pub const NEEDS: Requires = Requires {
    shared_bytes: 4096,
    subgroup_ops: crate::requires::ops::BASIC | crate::requires::ops::SHUFFLE,
    ..Requires::NONE
};
/// Each strip contains 145 GDP tiles and 16 + 24 shortcut rows.
pub const WIDTH: u32 = 185;
/// Eight unused GDP tiles in the final strip.
pub const STRIPS: u32 = 32;

/// Bits of the integer codes the launch reads; the router always has eight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bits {
    /// The input projections of the mixer: 4, 5 or 6.
    pub input: u8,
    /// The latent projection: 5 or 8.
    pub down: u8,
}

impl Bits {
    /// The recipe `fast-v0`.
    pub const FAST: Bits = Bits { input: 4, down: 5 };
    /// The end of the name of a kernel; empty for [`Bits::FAST`], whose kernels came first.
    pub(crate) fn suffix(self) -> String {
        if self == Bits::FAST {
            String::new()
        } else {
            format!("/i{}-d{}", self.input, self.down)
        }
    }
    /// The bits of the projections of a mixer, if there are kernels for them.
    pub(crate) fn of_input(g: &crate::gdp::GdpMixer) -> Option<u8> {
        (g.shape == moe_twin::trunk::GdpShape::NANO
            && g.proj.cols == 3072
            && g.proj.plan == RowPlan::WIDE)
            .then(|| (4..=6u8).find(|b| g.proj.format == WeightFormat::int_e4m4(*b)))
            .flatten()
    }
}

/// Push constants of the GDP product plus p3 gate offset, p12 down offset,
/// p13 shortcut input, p14 gate output and p15 shortcut output stride.
pub fn kernel(rows: u32, strict: bool, bits: Bits) -> Result<KernelSrc> {
    if !matches!(rows, 1..=4 | 8) || !matches!(bits.input, 4..=6) || !matches!(bits.down, 5 | 8) {
        return Err(Error::Plan(format!("joined input: {rows} rows, {bits:?}")));
    }
    let half = if rows == 8 { "/half4" } else { "" };
    let id = format!(
        "joined-input/fold32/r{rows}/strict{strict}{half}{}",
        bits.suffix()
    );
    let mut extra=crate::kernelgen::header(64,strict,&id).replacen("#version 450", "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require",1);
    let codes = WeightFormat::int_e4m4(bits.input);
    writeln!(
        extra,
        "#define R {rows}\n#define RT_WORDS {}\n#define CODE_WORDS {}\n#define ROW_WORDS {}",
        trunkgen::RT_WORDS,
        codes.code_words(3072),
        codes.row_words(3072)
    )
    .unwrap();
    let shared = r#"
#define EPI 1
#define KTAPS 4
#define CONV_CH 16896
#define BITS 4
#define AHEAD 2
layout(std430,set=0,binding=1) readonly buffer ProjW { uint w[]; } W;
layout(std430,set=0,binding=3) readonly buffer Activations { vec4 x[]; } XV;
layout(std430,set=0,binding=3) buffer Work { float f[]; } F;
layout(std430,set=0,binding=4) readonly buffer Params4 { uint p[]; } P;
layout(std430,set=0,binding=5) buffer Window { float s[]; } S;
#define PF(i) uintBitsToFloat(P.p[i])
shared float sh[128*R];
"#;
    extra.push_str(&shared.replace(
        "#define BITS 4\n",
        &format!("#define BITS {}\n", bits.input),
    ));
    extra.push_str(&crate::kernelgen::decoder(codes));
    if bits.input != 4 {
        // Codes that lie across words, as in the wave tiles.
        extra.push_str(super::dense::BFE_DECODER);
    }
    extra.push_str(&crate::mathfn::glsl());
    extra.push_str(
        r#"
layout(std430,set=0,binding=2) readonly buffer ShortcutW { uint w[]; } WM;
#undef AHEAD
#define AHEAD 1
#define LPR 64
#define WG WM
#define WD WM
"#,
    );
    for (tag, code, pc, base) in [("G", 8, 3, 0), ("D", bits.down, 12, 512)] {
        let fmt = WeightFormat::int_e4m4(code);
        writeln!(extra,"#define BITS{tag} {code}\n#define NBLK_{tag} 96\n#define CODE_WORDS_{tag} {}\n#define ROW_WORDS_{tag} {}",fmt.code_words(3072),fmt.row_words(3072)).unwrap();
        extra.push_str(&trunkgen::named_decoder(fmt, tag));
        writeln!(
            extra,
            r#"
void shortcut{tag}(uint row) {{
    uint q=gl_LocalInvocationID.x, li=q, so=0u;
    bool live=true;
    uint WB_{tag}=pc.p[{pc}];
    uint xb{tag}[R];
    PREC float acc{tag}[R];
    for(uint n=0u;n<R;n++) xb{tag}[n]=(pc.p[13]+min(n,max(1u,LIVE)-1u)*pc.p[5])>>2u;
    {}
    if(q==0u) for(uint n=0u;n<min(uint(R),LIVE);n++)
        F.f[pc.p[14]+n*pc.p[15]+{base}u+row]=acc{tag}[n];
}}
"#,
            trunkgen::dual_loop(tag)
        )
        .unwrap();
    }
    extra.push_str(
        r#"
void main() {
    uint strip=FIRST+gl_WorkGroupID.y;
    uint x=gl_WorkGroupID.x;
    if(strip>=32u || x>=185u) return;
    if(x<16u){shortcutG(strip*16u+x);return;}
    if(x<40u){shortcutD(strip*24u+x-16u);return;}
    uint q=gl_SubgroupSize<=64u ? gl_SubgroupID*gl_SubgroupSize+gl_SubgroupInvocationID : gl_LocalInvocationID.x;
    uint unit=strip*145u+x-40u;
    if(unit>=4632u) return;
    uint halfRow=(q>>5u)*2u;
    uint lane=q&31u;
    uint r0=unit*4u+halfRow;
    uint m=min(max(LIVE,1u),uint(R));
    PREC float sums[2*R];
    for(uint i=0u;i<2*R;i++) sums[i]=0.0;
    for(uint step=0u;step<3u;step++) {
        uint k=lane+(step==1u?64u:step==2u?32u:0u);
        uint base=pc.p[2]+r0*ROW_WORDS;
        for(uint g=0u;g<2u;g++) {
            for(uint j=0u;j<4u;j++) blk[4u*g+j]=W.w[base+g*ROW_WORDS+4u*k+j];
        }
        PREC vec4 t[2*R];
        for(uint i=0u;i<2*R;i++) t[i]=vec4(0.0);
        for(uint j=0u;j<8u;j++) {
            vec4 va=DEC4(0u,j),vb=DEC4(4u,j);
            for(uint n=0u;n<R;n++) {
                uint xb=(pc.p[4]+min(n,m-1u)*pc.p[5])>>2u;
                vec4 activation=XV.x[xb+8u*k+j];
                t[n]+=va*activation;
                t[R+n]+=vb*activation;
            }
        }
        for(uint g=0u;g<2u;g++) {
            float sc=BLOCK_SCALE(base+g*ROW_WORDS+CODE_WORDS,k);
            for(uint n=0u;n<R;n++) {
                vec4 v=t[g*R+n];
                PREC float b=sc*((v.x+v.y)+(v.z+v.w));
                PREC float term=0.0+b;
                sums[g*R+n]+=term;
            }
        }
    }
    if(gl_SubgroupSize>=32u && gl_SubgroupSize<=64u) {
        for(uint st=16u;st>0u;st>>=1u)
            for(uint i=0u;i<2*R;i++) sums[i]+=subgroupShuffleXor(sums[i],st);
    } else {
        for(uint i=0u;i<2*R;i++) sh[i*64u+q]=sums[i];
        barrier();
        for(uint st=16u;st>0u;st>>=1u) {
            if(lane<st) for(uint i=0u;i<2*R;i++) sh[i*64u+q]+=sh[i*64u+q+st];
            barrier();
        }
        if(lane==0u) for(uint i=0u;i<2*R;i++) sums[i]=sh[i*64u+q];
    }
    if(lane!=0u) return;
    for(uint g=0u;g<2u;g++) {
        uint row=r0+g;
        PREC float acc[R];
        for(uint n=0u;n<R;n++) acc[n]=sums[g*R+n];
"#);
    extra.push_str(trunkgen::PROD_EPILOGUE);
    extra.push_str("    }\n}\n");
    if bits.input != 4 {
        // The text above names the four words of a block of four-bit codes.
        for (from, to) in [
            (
                "for(uint j=0u;j<4u;j++) blk[4u*g+j]=W.w[base+g*ROW_WORDS+4u*k+j];",
                "for(uint j=0u;j<BITS;j++) blk[BITS*g+j]=W.w[base+g*ROW_WORDS+BITS*k+j];",
            ),
            ("vb=DEC4(4u,j)", "vb=DEC4(BITS,j)"),
        ] {
            if extra.matches(from).count() != 1 {
                return Err(Error::Plan("joined input source changed".into()));
            }
            extra = extra.replacen(from, to, 1);
        }
    }
    if rows == 8 {
        // One read of the codes, the sums of four rows at a time: the inputs
        // of eight rows at once would cost registers. Same terms, same order.
        for (from, to) in [
            (
                "        PREC vec4 t[2*R];\n        for(uint i=0u;i<2*R;i++) t[i]=vec4(0.0);",
                "        for(uint h=0u;h<R;h+=4u) {\n        PREC vec4 t[8];\n        for(uint i=0u;i<8u;i++) t[i]=vec4(0.0);",
            ),
            (
                "for(uint n=0u;n<R;n++) {\n                uint xb=(pc.p[4]+min(n,m-1u)",
                "for(uint n=0u;n<4u;n++) {\n                uint xb=(pc.p[4]+min(h+n,m-1u)",
            ),
            ("t[R+n]+=", "t[4u+n]+="),
            (
                "for(uint n=0u;n<R;n++) {\n                vec4 v=t[g*R+n];",
                "for(uint n=0u;n<4u;n++) {\n                vec4 v=t[g*4u+n];",
            ),
            (
                "sums[g*R+n]+=term;\n            }\n        }\n",
                "sums[g*R+h+n]+=term;\n            }\n        }\n        }\n",
            ),
        ] {
            if extra.matches(from).count() != 1 {
                return Err(Error::Plan("joined input source changed".into()));
            }
            extra = extra.replacen(from, to, 1);
        }
    }
    Ok(KernelSrc { id, glsl: extra })
}

/// The bits of the three matrices, if one launch can take them.
pub(crate) fn supports(
    g: &crate::gdp::GdpMixer,
    m: &crate::moe_block::MoeSublayer,
) -> Option<Bits> {
    let down = m.mats.down?;
    let input = Bits::of_input(g)?;
    let has = |m: &crate::trunk::MatrixRef, bits: u8| {
        m.cols == 3072 && m.format == WeightFormat::int_e4m4(bits) && m.plan == RowPlan::WIDE
    };
    if m.shape.experts != 512 || m.shape.latent != 768 || !has(&m.mats.gate, 8) {
        return None;
    }
    let down = [5, 8].into_iter().find(|b| has(&down, *b))?;
    Some(Bits { input, down })
}

/// Only accept complete matrices, with a shared arena chunk for both
/// shortcut weights. Build from the normal checked stages, never the labels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn join(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    ctx: &crate::trunk::TrunkCtx<'_>,
    counts: &mut CountSources,
    pre: &[Stage],
    mixer: &[Stage],
    bits: Bits,
    tile: Option<super::mixer_input::Tile>,
) -> Result<Option<Vec<Stage>>> {
    let [Stage::Work(g), Stage::Work(d), Stage::Work(router)] = pre else {
        return Ok(None);
    };
    let [_, Stage::Work(p), Stage::Work(state), Stage::Work(out)] = mixer else {
        return Ok(None);
    };
    if g.pc[1] != 512
        || d.pc[1] != 768
        || p.pc[1] != 18528
        || g.pc[8] != 0
        || d.pc[8] != 0
        || p.pc[8] != 0
        || g.buffers[0] != d.buffers[0]
        || g.pc[4] != d.pc[4]
        || g.pc[5] != p.pc[5]
        || d.pc[5] != p.pc[5]
        || g.pc[6] + 512 != d.pc[6]
        || g.pc[7] != d.pc[7]
    {
        return Ok(None);
    }
    let (src, width) = match tile {
        Some(t) => (
            super::mixer_input::kernel(ctx.stage, ctx.strict, t, bits)?,
            t.width(),
        ),
        None => (kernel(ctx.stage, ctx.strict, bits)?, WIDTH),
    };
    let mut joint = p.clone();
    joint.pipeline = match tile {
        Some(t) => super::mixer_input::pipeline(gpu, kernels, &src, t)?,
        None => gpu.pipeline(&src.id, &kernels.compiler.spirv(&src.glsl)?)?,
    };
    joint.label.push_str(" + shortcut products");
    joint.pc[3] = g.pc[2];
    joint.pc[12..16].copy_from_slice(&[d.pc[2], g.pc[4], g.pc[6], g.pc[7]]);
    joint.buffers[1] = g.buffers[0];
    joint.max_units = STRIPS;
    joint.x_groups = width;
    joint.seconds_per_unit = [p, g, d]
        .iter()
        .map(|w| w.seconds_per_unit * f64::from(w.max_units))
        .sum::<f64>()
        / f64::from(STRIPS);
    let mut result = Vec::new();
    for mut w in [joint, router.clone(), state.clone(), out.clone()] {
        w.count_source = counts.fixed(w.max_units);
        result.push(Stage::Work(w));
    }
    Ok(Some(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compile_joined_inputs() {
        let mut kernels = crate::kernels::for_test("compile_joined_inputs");
        for (input, down) in [(4, 5), (5, 8), (6, 8)] {
            let bits = Bits { input, down };
            for r in [1, 2, 3, 4, 8] {
                let k = kernel(r, true, bits).unwrap();
                assert!(k.glsl.contains("subgroupShuffleXor"));
                assert_eq!(k.id.contains("/i"), bits != Bits::FAST);
                assert!(crate::requires::scan_glsl(&k.glsl).within(NEEDS));
                if let Some(kernels) = &mut kernels {
                    kernels.compiler.spirv(&k.glsl).unwrap();
                }
            }
        }
        assert!(kernel(5, true, Bits::FAST).is_err());
        assert!(kernel(4, true, Bits { input: 8, down: 8 }).is_err());
    }
}
