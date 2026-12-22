//! Four lanes own the four ordered partial sums of one value. A head uses
//! eight waves on wave32 devices. State stays in registers between rows.
use super::gdp::{common_head, hexdef};
use crate::{
    Error, Result,
    device::Capabilities,
    requires::{Requires, ops},
    variant::rig::KernelSrc,
};
use std::fmt::Write;

/// Shared normalized projections and reduction exchange, in bytes.
pub const NEEDS: Requires = Requires {
    min_subgroup: 4,
    subgroup_ops: ops::BASIC | ops::SHUFFLE,
    shared_bytes: 3072,
};

/// The subgroup mapping needs full power-of-two waves, not a particular width.
pub fn check(c: &Capabilities) -> Result<()> {
    let limits = c.limits();
    if let Some(reason) = NEEDS.unmet(&limits) {
        return Err(Error::Plan(reason.to_string()));
    }
    if !limits.subgroup_size.is_power_of_two()
        || limits.subgroup_size > 128
        || c.max_work_group_invocations < 256
        || c.max_work_group_size[0] < 256
    {
        return Err(Error::Plan(
            "quad state needs 256 lanes and full subgroups".into(),
        ));
    }
    Ok(())
}

/// Nano shape, standard state ABI and arithmetic order.
pub fn kernel(eps: f32, rows: u32) -> Result<KernelSrc> {
    if !matches!(rows, 1..=4 | 8) {
        return Err(Error::Plan("quad state: expected one to four rows".into()));
    }
    let id = format!("gdp-quad/r{rows}/e{:08x}", eps.to_bits());
    let mut s=common_head(&id,256,false).replacen("#version 450", "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require",1);
    writeln!(
        s,
        "#define ROWS {rows}\n#define RT {}",
        crate::trunkgen::RT_WORDS
    )
    .unwrap();
    hexdef(&mut s, "EPS_OUT", eps);
    hexdef(&mut s, "EPS_KEY", moe_twin::trunk::GDP_KEY_EPS);
    hexdef(&mut s, "Q_SCALE", 1.0 / 128f32.sqrt());
    s.push_str(&crate::mathfn::glsl());
    s.push_str(
        r#"
layout(std430,set=0,binding=1) buffer State { float z[]; } S;
layout(std430,set=0,binding=3) buffer Work { float f[]; } F;
layout(std430,set=0,binding=4) readonly buffer Params4 { uint p[]; } P;
#define PARAM(i) uintBitsToFloat(P.p[pc.p[3] + (i)])
shared float exchangeSum[256];
shared float key[512];

// Broadcast the same binary tree to both halves. Squares are non-negative.
float tree(uint lane, float initial, uint last) {
    precise float a=initial;
    for (uint st=32u*last; st>=last; st>>=1u) {
        if (st>=gl_SubgroupSize) {
            exchangeSum[lane]=a;
            barrier();
            a+=exchangeSum[lane^st];
            barrier();
        } else {
            a+=subgroupShuffleXor(a,st);
        }
    }
    return a;
}
void main(){
    uint lane=gl_SubgroupID*gl_SubgroupSize+gl_SubgroupInvocationID;
    uint h=FIRST+gl_WorkGroupID.y;
    if(h>=24u) return;
    uint v=lane>>2u, c=lane&3u;
    uint j=lane>>6u, i=lane&63u;
    uint prev=0xffffffffu;
    uint row=pc.p[5]+(h*64u+v)*128u+c;
"#,
    );
    for k in 0..32 {
        writeln!(s, "    precise float z{k}=0.0;").unwrap();
    }
    s.push_str(
        r#"
    for(uint n=0u;n<min(max(LIVE,1u),uint(ROWS));n++) {
        uint rb=pc.p[4]+n*RT;
        uint src=P.p[rb+1u], dst=P.p[rb+2u];
        uint y=pc.p[1]+n*pc.p[2];
        uint base=y+(j==3u?h*128u:3072u+(h*3u+j)*128u)+i;
        float a=F.f[base], b=F.f[base+64u];
        precise float da=F.f[y+18432u+h]+PARAM(24u+h);
        precise float ga=PARAM(h)*det_softplus(da);
        float gamma=det_exp(ga);
        if(n==0u || prev!=src){
"#,
    );
    for k in 0..32 {
        writeln!(s, "            z{k}=S.z[src+row+{}u];", 4 * k).unwrap();
    }
    s.push_str(
        r#"
        }
        prev=dst;
        precise float ss=a*a+b*b;
        precise float ms=tree(lane,ss,1u)+EPS_KEY;
        precise float scale=det_rsqrt(ms);
        if(j==3u) scale*=Q_SCALE;
        precise float ka=a*scale, kb=b*scale;
        key[128u*j+i]=ka;
        key[128u*j+i+64u]=kb;
        barrier();
        float gated=0.0;
"#,
    );
    for step in 0..4 {
        s.push_str("        {\n            precise float sum=0.0;\n");
        for k in 0..32 {
            if step == 0 {
                writeln!(s, "            z{k}*=gamma;").unwrap();
            }
            writeln!(
                s,
                "            precise float k{k}=key[{}u+c]; sum+=z{k}*k{k};",
                128 * step + 4 * k
            )
            .unwrap();
            if step == 3 {
                writeln!(s, "            S.z[dst+row+{}u]=z{k};", 4 * k).unwrap();
            }
        }
        s.push_str(
            r#"
            precise float pair=sum+subgroupShuffleXor(sum,1u);
            precise float dt=pair+subgroupShuffleXor(pair,2u);
"#,
        );
        if step < 3 {
            writeln!(s,"            precise float diff=F.f[y+{}u+h*192u+v]-dt;\n            precise float coef=det_sigmoid(F.f[y+{}u+h*3u])*diff;",12288+step*64,18456+step).unwrap();
            for k in 0..32 {
                writeln!(s, "            z{k}+=coef*k{k};").unwrap();
            }
        } else {
            s.push_str(
                "            precise float g=dt*det_silu(F.f[y+16896u+h*64u+v]); gated=g;\n",
            );
        }
        s.push_str("        }\n");
    }
    s.push_str(
        r#"
        // Finish reading the keys before the next row overwrites them.
        barrier();
        precise float sq=gated*gated;
        precise float rms=tree(lane,sq,4u)*(1.0/64.0)+EPS_OUT;
        if(c==0u){
            precise float outv=(gated*det_rsqrt(rms))*PARAM(48u+h*64u+v);
            F.f[pc.p[6]+n*pc.p[7]+h*64u+v]=outv;
        }
    }
}
"#,
    );
    Ok(KernelSrc { id, glsl: s })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn register_state_limits() {
        let mut kernels = crate::kernels::for_test("register_state_limits");
        for r in [1, 2, 3, 4, 8] {
            let k = kernel(1e-5, r).unwrap();
            assert!(k.glsl.contains(&format!("#define ROWS {r}")));
            assert!(crate::requires::scan_glsl(&k.glsl).within(NEEDS));
            assert_eq!(
                crate::requires::scan_shared_bytes(&k.glsl),
                Some(NEEDS.shared_bytes)
            );
            if let Some(kernels) = &mut kernels {
                kernels.compiler.spirv(&k.glsl).unwrap();
            }
        }
        assert!(kernel(1e-5, 0).is_err());
        assert!(kernel(1e-5, 5).is_err());
    }
}
