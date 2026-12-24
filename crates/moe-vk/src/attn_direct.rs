//! Resolve selected positions once, retaining addresses rather than KV copies.
use super::{ATTN_LS, AttnLayout, AttnShape};
use crate::{
    error::{Error, Result},
    kernelgen::header,
    variant::rig::KernelSrc,
    variant8::attn::chunk_kloop,
};
use std::fmt::Write;

/// The two high address bits tag a pool or the pending records in P1.
/// A storage buffer has at most 2^32 bytes, so a vec4 index fits in 28 bits.
pub fn sources(l: &AttnLayout, strict: bool) -> Result<(KernelSrc, KernelSrc)> {
    if l.shape != AttnShape::NANO || l.page != 256 {
        return Err(Error::Plan("direct attention needs nano pages".into()));
    }
    let mut k = chunk_kloop(l, strict)?;
    let id = format!("{}/direct", k.id);
    k.glsl = k.glsl.replace(&k.id, &id);
    k.id = id;
    let packed = l.store.packed();
    if packed {
        let (old, new) = ("{ vec4 v[]; } KVC;", "{ uint v[]; } KVC;");
        if k.glsl.matches(old).count() != 1 {
            return Err(Error::Plan(format!("missing attention anchor {old}")));
        }
        k.glsl = k.glsl.replacen(old, new, 1);
    }
    for (old, new) in [
        (
            "layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } T;",
            if packed { LOAD_PACKED } else { LOAD },
        ),
        (
            "uint J = T.t[RT + r * 16u + 4u];",
            "uint J = min(MAP.t[r*(TOPK+1u)],uint(TOPK));",
        ),
        (
            "uint kb = ((r * TOPK + j) * KVW) >> 2u;",
            "uint kb = valid ? MAP.t[r*(TOPK+1u)+1u+j] : 0u;",
        ),
        ("KVC.v[kb + c]", "fetchKV(kb,c)"),
        (
            "KVC.v[(((r * TOPK + b * LS + q) * KVW + DA) >> 2u) + c]",
            "fetchKV(MAP.t[r*(TOPK+1u)+1u+b*LS+q],DA/4u+c)",
        ),
    ] {
        if k.glsl.matches(old).count() != 1 {
            return Err(Error::Plan(format!("missing attention anchor {old}")));
        }
        k.glsl = k.glsl.replacen(old, new, 1);
    }
    let id = format!("attn-address/{}", l.name());
    let mut glsl = header(ATTN_LS, true, &id);
    glsl.push_str(&l.defines());
    if packed {
        // Word addresses of records: those of the pages, or of the pending slots with a tag.
        let mut map = MAP.to_owned();
        for (old, new) in [
            (
                "addr=(T.t[pe]<<30u)|((T.t[pe+1u]+(s&(PAGE-1u))*KVW)>>2u);",
                "addr=T.t[pe+1u]+(s&(PAGE-1u))*KREC;",
            ),
            (
                "addr=0x80000000u|((P1+slot*P1S+AH*DA)>>2u);",
                "addr=0x40000000u|(slot*PKS+KVW);",
            ),
        ] {
            if map.matches(old).count() != 1 {
                return Err(Error::Plan(format!("missing address anchor {old}")));
            }
            map = map.replacen(old, new, 1);
        }
        glsl.push_str(&map);
    } else {
        glsl.push_str(MAP);
    }
    Ok((KernelSrc { id, glsl }, k))
}
const MAP: &str = r#"
layout(std430,set=0,binding=2) readonly buffer B2 {uint s[];} SEL;
layout(std430,set=0,binding=3) readonly buffer B3 {uint t[];} T;
layout(std430,set=0,binding=4) writeonly buffer B4 {uint t[];} MAP;
void main(){
 uint r=FIRST+gl_WorkGroupID.y, rt=RT+16u*r;
 uint j=gl_WorkGroupID.x*LS+gl_LocalInvocationID.x;
 uint count=min(T.t[rt+4u],uint(TOPK)),base=r*(TOPK+1u);
 if(j==0u) MAP.t[base]=count;
 if(j>=count) return;
 uint s=T.t[rt+3u]!=0u ? SEL.s[r*TOPK+j] : j;
 uint n=T.t[rt+1u];
 uint addr=0u;
 if(s<n && s<SCS){
    uint pe=PG+(T.t[rt]*MAXP+(s>>PSHIFT))*2u;
    addr=(T.t[pe]<<30u)|((T.t[pe+1u]+(s&(PAGE-1u))*KVW)>>2u);
 }else if(s>=n && s-n<T.t[rt+2u] && s-n<RMAX){
    uint slot=T.t[rt+8u+s-n];
    addr=0x80000000u|((P1+slot*P1S+AH*DA)>>2u);
 }
 MAP.t[base+1u+j]=addr;
}
"#;
const LOAD: &str = r#"
layout(std430,set=0,binding=4) readonly buffer B4 {uint t[];} MAP;
layout(std430,set=0,binding=5) readonly buffer B5 {vec4 v[];} SECOND;
vec4 fetchKV(uint addr,uint c){
 uint i=(addr&0x3fffffffu)+c;
 if(addr>=0x80000000u) return A.a[i];
 if(addr>=0x40000000u) return SECOND.v[i];
 return KVC.v[i];
}
"#;
/// The second pool binding holds the pending slots.
const LOAD_PACKED: &str = r#"
layout(std430,set=0,binding=4) readonly buffer B4 {uint t[];} MAP;
layout(std430,set=0,binding=5) readonly buffer B5 {uint v[];} SECOND;
vec4 fetchKV(uint addr,uint c){
 uint i=addr&0x3fffffffu;
 if(addr>=0x40000000u) return REC4(SECOND.v,i,c,KVW);
 return REC4(KVC.v,i,c,KVW);
}
"#;
/// Two independent 64-way reductions per group. Sixteen groups now cover
/// 2048 records. No extra rounding: the final reducer still sees 32 sums.
/// The half with no work participates through the last barrier.
pub fn pair(mut k: KernelSrc) -> Result<KernelSrc> {
    let id = format!("{}/pair", k.id);
    k.glsl = k.glsl.replace(&k.id, &id);
    k.id = id;
    for (old, new) in [
        ("layout(local_size_x = LS)", "layout(local_size_x = 128)"),
        (
            "uint lane = gl_LocalInvocationID.x;",
            "uint lane = gl_LocalInvocationID.x % LS; uint side = gl_LocalInvocationID.x / LS; uint bias = side * AH * LS;",
        ),
        (
            "uint b = gl_WorkGroupID.x;",
            "uint b = gl_WorkGroupID.x * 2u + side;",
        ),
        (
            "if (b * LS >= J) return;",
            "if (gl_WorkGroupID.x * 2u * LS >= J) return;",
        ),
        (
            "uint cnt = min(LS, J - b * LS);",
            "uint cnt = min(LS, J - min(J,b * LS));",
        ),
        (
            "uint ob = (r * NB + b) * PS;",
            "if (b * LS >= J) return;\n    uint ob = (r * NB + b) * PS;",
        ),
    ] {
        if k.glsl.matches(old).count() != 1 {
            return Err(Error::Plan(format!("missing pair anchor {old}")));
        }
        k.glsl = k.glsl.replacen(old, new, 1);
    }
    for array in ["psh", "ssh", "wsh"] {
        let decl = format!("shared float {array}[bias + AH * LS];");
        k.glsl = k
            .glsl
            .replace(&format!("{array}["), &format!("{array}[bias + "));
        if k.glsl.matches(&decl).count() != 1 {
            return Err(Error::Plan("missing shared array".into()));
        }
        k.glsl = k
            .glsl
            .replacen(&decl, &format!("shared float {array}[2 * AH * LS];"), 1);
    }
    Ok(k)
}

/// Each quarter owns four heads. Stage each selected record only once across
/// quarters, transposing the key tile and reusing its storage for values.
pub fn quad(mut k: KernelSrc) -> Result<KernelSrc> {
    let id = format!("{}/quad", k.id);
    let (prefix, _) = k
        .glsl
        .split_once("shared float wsh[AH * LS];")
        .ok_or_else(|| Error::Plan("missing direct chunk anchor".into()))?;
    if !prefix.contains("local_size_x = LS") || !prefix.contains("vec4 fetchKV(") {
        return Err(Error::Plan("need a direct chunk".into()));
    }
    k.glsl = prefix
        .replace("local_size_x = LS", "local_size_x = 256")
        .replace(&k.id, &id);
    k.glsl.push_str(QUAD);
    k.id = id;
    Ok(k)
}
/// [`quad`] with the values all lanes of a wave share taken from a register of
/// one lane: a query column and the weight of a record are the same for all 64
/// lanes, which loaded each of them on their own. The products, their order and
/// the trees stay. Runs on waves of 32 and 64 lanes ([`cast_fits`]).
pub fn cast(k: KernelSrc) -> Result<KernelSrc> {
    let mut k = quad(k)?;
    let id = format!("{}/cast", k.id);
    k.glsl = k.glsl.replace(&k.id, &id);
    k.id = id;
    let mut dots = String::new();
    for h in 0..4 {
        for i in 0..16 {
            let at = 16 * h + i;
            let from = if at < 32 { "qa" } else { "qb_" };
            writeln!(
                dots,
                "  {{precise vec4 p=cache[lane*17u+{i}u]*subgroupBroadcast({from},{}u);dotp[{h}]+=p;}}",
                at % 32
            )
            .unwrap();
        }
    }
    let mut sums = String::new();
    for q in 0..64 {
        if q % 16 == 0 {
            if q > 0 {
                sums.push_str("  barrier();\n");
            }
            writeln!(
                sums,
                "  for(uint i=group;i<16u;i+=4u)cache[i*64u+lane]={q}u+i<cnt?fetchKV(MAP.t[pos+{q}u+i],64u+lane):vec4(0.);\n  barrier();"
            )
            .unwrap();
        }
        let from = if q < 32 { "wa" } else { "wb" };
        writeln!(sums, "  {{vec4 v=cache[{}u+lane];", (q % 16) * 64).unwrap();
        for h in 0..4 {
            writeln!(
                sums,
                "   {{precise vec4 p=v*subgroupBroadcast({from}[{h}],{}u);sum[{h}]+=p;}}",
                q % 32
            )
            .unwrap();
        }
        sums.push_str("  }\n");
    }
    for (old, new) in [
        (
            "#version 450",
            "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_ballot : require",
        ),
        (
            "uint lid=gl_LocalInvocationID.x,",
            "uint lid=gl_SubgroupID*gl_SubgroupSize+gl_SubgroupInvocationID,",
        ),
        (
            "  barrier();\n  for(uint i=0u;i<16u;i++){\n   vec4 k=cache[lane*17u+i];\n   for(uint h=0u;h<4u;h++){\n    precise vec4 p=k*A.a[qb+64u*h+c+i];dotp[h]+=p;\n   }\n  }\n",
            &format!(
                "  uint own=lane&31u;\n  vec4 qa=A.a[qb+64u*(own>>4u)+c+(own&15u)];\n  vec4 qb_=A.a[qb+64u*(2u+(own>>4u))+c+(own&15u)];\n  barrier();\n{dots}"
            ),
        ),
        (
            " for(uint q=0u;q<cnt;q+=16u){\n  for(uint i=group;i<16u;i+=4u)if(q+i<cnt)cache[i*64u+lane]=fetchKV(MAP.t[pos+q+i],64u+lane);\n  barrier();\n  for(uint i=0u;i<min(16u,cnt-q);i++){\n   vec4 v=cache[i*64u+lane];\n   for(uint h=0u;h<4u;h++){\n    precise vec4 p=v*wt[(hh+h)*64u+q+i];sum[h]+=p;\n   }\n  }\n  barrier();\n }\n",
            &format!(
                " float wa[4],wb[4];\n for(uint h=0u;h<4u;h++){{uint a=(hh+h)*64u+(lane&31u);wa[h]=wt[a];wb[h]=wt[a+32u];}}\n{{\n{sums} }}\n"
            ),
        ),
    ] {
        if k.glsl.matches(old).count() != 1 {
            return Err(Error::Plan(format!("missing cast anchor {old}")));
        }
        k.glsl = k.glsl.replacen(old, new, 1);
    }
    Ok(k)
}

/// [`quad`] or [`cast`] with fewer waits: a lane reads the addresses of its four records once, then
/// their values together. One by one, every record waits for its address and for its values. Same
/// values in the same places.
pub fn together(mut k: KernelSrc) -> Result<KernelSrc> {
    let id = format!("{}/together", k.id);
    k.glsl = k.glsl.replace(&k.id, &id);
    k.id = id;
    let keys = " for(uint c=0u;c<64u;c+=16u){\n  for(uint q=lid/16u;q<64u;q+=16u){\n   uint col=lid%16u;\n   cache[q*17u+col]=q<cnt?fetchKV(MAP.t[pos+q],c+col):vec4(0.);\n  }\n";
    let values = "for(uint i=group;i<16u;i+=4u)if(q+i<cnt)cache[i*64u+lane]=fetchKV(MAP.t[pos+q+i],64u+lane);";
    let fetch = "vec4 fetchKV(uint addr,uint c){";
    let missing = |a: &str| Error::Plan(format!("missing attention anchor {a}"));
    for (old, new) in [
        ("shared vec4 cache[64*17];", TOGETHER),
        (
            keys,
            " uint at_[4];\n for(uint i=0u;i<4u;i++)at_[i]=MAP.t[pos+min(lid/16u+16u*i,cnt-1u)];\n for(uint c=0u;c<64u;c+=16u){\n  uint col=lid%16u;\n  vec4 v_[4]=fetch4(at_,c+col);\n  for(uint i=0u;i<4u;i++){uint q=lid/16u+16u*i;cache[q*17u+col]=q<cnt?v_[i]:vec4(0.);}\n",
        ),
    ] {
        if k.glsl.matches(old).count() != 1 || !k.glsl.contains(fetch) {
            return Err(missing(old));
        }
        k.glsl = k.glsl.replacen(old, new, 1);
    }
    let four = |q: &str, zero: bool| {
        format!(
            "{{uint a_[4];for(uint i=0u;i<4u;i++)a_[i]=MAP.t[pos+min({q}+group+4u*i,cnt-1u)];vec4 v_[4]=fetch4(a_,64u+lane);for(uint i=0u;i<4u;i++)cache[(group+4u*i)*64u+lane]={};}}",
            if zero {
                format!("{q}+group+4u*i<cnt?v_[i]:vec4(0.)")
            } else {
                "v_[i]".into()
            }
        )
    };
    if k.glsl.matches(values).count() == 1 {
        k.glsl = k.glsl.replacen(values, &four("q", false), 1);
    } else {
        for q in [0, 16, 32, 48] {
            let old = format!(
                "for(uint i=group;i<16u;i+=4u)cache[i*64u+lane]={q}u+i<cnt?fetchKV(MAP.t[pos+{q}u+i],64u+lane):vec4(0.);"
            );
            if k.glsl.matches(&old).count() != 1 {
                return Err(missing(&old));
            }
            k.glsl = k.glsl.replacen(&old, &four(&format!("{q}u"), true), 1);
        }
    }
    Ok(k)
}
/// Four records of a lane. Almost all lie in the first pool, whose addresses have no tag.
const TOGETHER: &str = r#"shared vec4 cache[64*17];
vec4[4] fetch4(uint a[4],uint c){
 vec4 v[4];
 if((a[0]|a[1]|a[2]|a[3])<0x40000000u){for(uint i=0u;i<4u;i++)v[i]=fetchKV(a[i]&0x3fffffffu,c);}
 else{for(uint i=0u;i<4u;i++)v[i]=fetchKV(a[i],c);}
 return v;
}"#;

/// Whether the waves of the device can run [`cast`].
pub fn cast_fits(c: &crate::device::Capabilities) -> bool {
    matches!(c.subgroup_size, 32 | 64) && CAST_NEEDS.unmet(&c.limits()).is_none()
}
const CAST_NEEDS: crate::requires::Requires = crate::requires::Requires {
    min_subgroup: 32,
    subgroup_ops: crate::requires::ops::BASIC | crate::requires::ops::BALLOT,
    shared_bytes: 29_696,
};
const QUAD: &str = r#"
shared vec4 cache[64*17];
shared float peak[16*64];
shared float den[16*64];
shared float wt[16*64];
void main(){
 uint lid=gl_LocalInvocationID.x,lane=lid%64u,group=lid/64u;
 uint r=FIRST+gl_WorkGroupID.y,b=gl_WorkGroupID.x;
 uint base=r*(TOPK+1u),j=b*64u;
 uint J=min(MAP.t[base],uint(TOPK));
 if(j>=J)return;
 uint cnt=min(64u,J-j),pos=base+1u+j;
 uint hh=4u*group,qb=(P1+r*P1S+hh*DA)>>2u;
 precise vec4 dotp[4];for(uint h=0u;h<4u;h++)dotp[h]=vec4(0.);
 // Four blocks of sixteen columns. A bank rotation between consecutive
 // records avoids the 16-vector stride during the dot products.
 for(uint c=0u;c<64u;c+=16u){
  for(uint q=lid/16u;q<64u;q+=16u){
   uint col=lid%16u;
   cache[q*17u+col]=q<cnt?fetchKV(MAP.t[pos+q],c+col):vec4(0.);
  }
  barrier();
  for(uint i=0u;i<16u;i++){
   vec4 k=cache[lane*17u+i];
   for(uint h=0u;h<4u;h++){
    precise vec4 p=k*A.a[qb+64u*h+c+i];dotp[h]+=p;
   }
  }
  barrier();
 }
 precise float score[4];
 for(uint h=0u;h<4u;h++){
  vec4 t=dotp[h];precise float v=((t.x+t.y)+(t.z+t.w))*INV_ROOT;
  score[h]=lane<cnt?v:NEG_BIG;peak[(hh+h)*64u+lane]=score[h];
 }
 barrier();
 for(uint d=32u;d>0u;d>>=1u){
  if(lane<d)for(uint h=0u;h<4u;h++){uint a=(hh+h)*64u+lane;peak[a]=max(peak[a],peak[a+d]);}
  barrier();
 }
 for(uint h=0u;h<4u;h++){
  uint a=(hh+h)*64u;precise float df=score[h]-peak[a];
  float w=lane<cnt?det_exp(df):0.;wt[a+lane]=w;den[a+lane]=w;
 }
 barrier();
 for(uint d=32u;d>0u;d>>=1u){
  if(lane<d)for(uint h=0u;h<4u;h++){uint a=(hh+h)*64u+lane;den[a]+=den[a+d];}
  barrier();
 }
 precise vec4 sum[4];for(uint h=0u;h<4u;h++)sum[h]=vec4(0.);
 for(uint q=0u;q<cnt;q+=16u){
  for(uint i=group;i<16u;i+=4u)if(q+i<cnt)cache[i*64u+lane]=fetchKV(MAP.t[pos+q+i],64u+lane);
  barrier();
  for(uint i=0u;i<min(16u,cnt-q);i++){
   vec4 v=cache[i*64u+lane];
   for(uint h=0u;h<4u;h++){
    precise vec4 p=v*wt[(hh+h)*64u+q+i];sum[h]+=p;
   }
  }
  barrier();
 }
 uint ob=(r*NB+b)*PS;
 for(uint h=0u;h<4u;h++){
  uint o=ob+(hh+h)*DA+4u*lane;
  for(uint i=0u;i<4u;i++)PART.p[o+i]=sum[h][i];
 }
 if(lid<16u){PART.p[ob+4096u+lid]=peak[lid*64u];PART.p[ob+4112u+lid]=den[lid*64u];}
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn paired_keeps_the_tree_and_splits_shared_storage() {
        let l = AttnLayout {
            shape: AttnShape::NANO,
            page: 256,
            max_pages: 72,
            stage: 3,
            store: crate::kvstore::StorePrecision::F32,
        };
        let (_, k) = sources(&l, true).unwrap();
        let four = quad(k.clone()).unwrap();
        assert!(four.glsl.contains("local_size_x = 256"));
        assert!(four.glsl.contains("shared vec4 cache[64*17]"));
        let c = cast(k.clone()).unwrap();
        assert!(!c.glsl.contains("*A.a[") && !c.glsl.contains("v*wt["));
        assert!(crate::requires::scan_glsl(&c.glsl).within(CAST_NEEDS));
        assert_eq!(crate::requires::scan_shared_bytes(&c.glsl), Some(29_696));
        if let Some(mut kernels) = crate::kernels::for_test("cast attention kernel") {
            kernels.compiler.spirv(&c.glsl).unwrap();
        }
        for k in [quad(k.clone()).unwrap(), c.clone()] {
            let t = together(k.clone()).unwrap();
            assert!(
                t.id.ends_with("/together") && t.glsl.contains("vec4 v_[4]=fetch4(at_,c+col);")
            );
            assert_eq!(t.glsl.matches("fetchKV(").count(), 3);
            assert!(crate::requires::scan_glsl(&t.glsl).within(CAST_NEEDS));
            if let Some(mut kernels) = crate::kernels::for_test("attention kernel, four records") {
                kernels.compiler.spirv(&t.glsl).unwrap();
            }
        }
        // The records of a packed store come through the same function.
        for store in [
            crate::kvstore::StorePrecision::F16,
            crate::kvstore::StorePrecision::Fp8,
        ] {
            let (_, k) = sources(&AttnLayout { store, ..l }, true).unwrap();
            let c = cast(k).unwrap();
            assert_eq!(c.glsl.matches("fetchKV(MAP.t[").count(), 5);
            if let Some(mut kernels) = crate::kernels::for_test("cast attention kernel") {
                kernels.compiler.spirv(&c.glsl).unwrap();
            }
        }
        let p = pair(k).unwrap();
        assert!(p.glsl.contains("local_size_x = 128"));
        assert!(p.glsl.contains("[2 * AH * LS]"));
        assert!(p.glsl.contains("if (b * LS >= J) return;\n    uint ob"));
        assert!(!p.glsl.contains("psh[h * LS"));
    }
}
