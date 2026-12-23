//! Row-specialized streaming score for the four-head F32 indexer.
use super::{AttnLayout, IDX_LS, IdxKernel, SKEY, header};

/// The cache key includes the physical row capacity, not just the layout name.
pub fn source(l: &AttnLayout, strict: bool, enabled: bool) -> (String, String) {
    let std = IdxKernel::Score;
    if !enabled
        || l.store.packed()
        || !(1..=4).contains(&l.stage)
        || l.shape.idx_heads != 4
        || l.shape.idx_dim != 128
    {
        return (std.id(l, strict), std.glsl(l, strict));
    }
    let id = format!("{}-stream{}", std.id(l, strict), l.stage);
    let mut src = header(IDX_LS, strict, &id);
    src.push_str(&l.defines());
    src.push_str(SKEY);
    src.push_str(&format!("#define ROWS {}\n", l.stage));
    src.push_str(BODY);
    (id, src)
}

const BODY: &str = r#"
layout(std430, set=0, binding=1) readonly buffer B1 { vec4 k[]; } KEYS;
layout(std430, set=0, binding=2) readonly buffer B2 { vec4 a[]; } A;
layout(std430, set=0, binding=3) writeonly buffer B3 { float s[]; } SC;
layout(std430, set=0, binding=4) buffer B4 { uint h[]; } H;
layout(std430, set=0, binding=5) readonly buffer B5 { uint t[]; } T;
void main() {
    uint lane=gl_LocalInvocationID.x, unit=FIRST+gl_WorkGroupID.y;
    uint tb=pc.p[1]+4u*unit, first=LS*gl_WorkGroupID.x, i=first+lane;
    uint count=min(T.t[tb+1u],pc.p[2]==0u ? uint(PAGE) : uint(RMAX));
    if(i>=count) return;
    uint s=T.t[tb+2u]+i, mask=T.t[tb+3u];
    if(s>=SCS) return;
    uint kb=pc.p[2]==0u ? (T.t[tb]+i*DI)>>2u : T.t[RT+unit*16u+8u+i]*(DI/4u);
    PREC vec4 sums[ROWS*IH];
    for(uint a=0u;a<ROWS*IH;++a) sums[a]=vec4(0.0);
    // Stream one key vector through all accumulators before loading the next.
    for(uint j=0u;j<DI/4u;++j) {
        vec4 k=KEYS.k[kb+j];
        for(uint a=0u;a<ROWS*IH;++a) {
            PREC vec4 prod=k*A.a[(QI>>2u)+a*(DI/4u)+j];
            sums[a]+=prod;
        }
    }
    for(uint r=0u;r<ROWS;++r) {
        if((mask&(1u<<r))==0u) continue;
        PREC float score=0.0;
        for(uint h=0u;h<IH;++h) {
            PREC vec4 t=sums[r*IH+h];
            PREC float d=(t.x+t.y)+(t.z+t.w);
            PREC float term=uintBitsToFloat(H.h[OMH+r*8u+h])*max(d,0.0);
            score+=term;
        }
        if(floatBitsToUint(score)==0x80000000u) score=0.0;
        SC.s[r*SCS+s]=score;
        if(T.t[RT+16u*r+3u]!=0u) atomicAdd(H.h[r*HS+(skey(score)>>21u)],1u);
    }
    if(lane==0u) atomicAdd(H.h[STAT],min(uint(LS),count-first));
}
"#;
