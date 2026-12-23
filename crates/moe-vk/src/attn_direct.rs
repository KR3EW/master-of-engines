//! Resolve selected positions once, retaining addresses rather than KV copies.
use super::{ATTN_LS, AttnLayout, AttnShape};
use crate::{
    error::{Error, Result},
    kernelgen::header,
    variant::rig::KernelSrc,
    variant8::attn::chunk_kloop,
};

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
        let p = pair(k).unwrap();
        assert!(p.glsl.contains("local_size_x = 128"));
        assert!(p.glsl.contains("[2 * AH * LS]"));
        assert!(p.glsl.contains("if (b * LS >= J) return;\n    uint ob"));
        assert!(!p.glsl.contains("psh[h * LS"));
    }
}
