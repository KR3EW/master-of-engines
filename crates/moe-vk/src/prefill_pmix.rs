//! Optional combined expert mix and latent normalization.
use crate::device::{Gpu, PipelineId};
use crate::error::{Error, Result};
use crate::kernelgen::header;
use crate::kernels::Kernels;
/// One workgroup per token, four adjacent values per thread. Keep the
/// intermediate latent private; reduce its squares with the scalar read tree.
pub fn source(eps: f32) -> (String, String) {
    let id = format!("pmix-192-{:08x}", eps.to_bits());
    let mut s = header(192, true, &id);
    s += &format!(
        "#define EPS uintBitsToFloat({}u)\n#define INV uintBitsToFloat({}u)\n",
        eps.to_bits(),
        (1.0 / 768f32).to_bits()
    );
    s += &crate::mathfn::glsl();
    s += r#"
layout(std430,binding=1) readonly buffer Table { uint t[]; } T;
layout(std430,binding=2) readonly buffer Experts { vec4 v[]; } Z;
layout(std430,binding=3) writeonly buffer Work { vec4 v[]; } F;
layout(std430,binding=4) readonly buffer Params4 { float v[]; } P;
shared vec4 squares[192];
shared float sum[64];
void main(){
 uint row=FIRST+gl_WorkGroupID.y;
 uint lane=gl_LocalInvocationID.x;
 uint mb=pc.p[1]+row*22u, pb=pc.p[5];
 uint ob=(pc.p[3]+row*pc.p[4])/4u+lane;
 if(row>=LIVE || mb+21u>=T.t.length() || pb+768u>=P.v.length())return;
 uint count=min(T.t[mb],10u);
 precise vec4 acc=vec4(0.0);
"#;
    for k in 0..10 {
        s += &format!(
            "if({k}u<count){{ uint slot=T.t[mb+{}u]; if(slot<Z.v.length()/192u)acc+=uintBitsToFloat(T.t[mb+{}u])*Z.v[slot*192u+lane]; }}\n",
            2 * k + 2,
            2 * k + 3
        );
    }
    s += r#"
 precise vec4 m=vec4(0.0)+acc*P.v[pb];
 squares[lane]=m*m;
 barrier();
 if(lane<64u){
   precise float a=0.0;
   for(uint i=lane/4u;i<192u;i+=16u)a+=squares[i][lane%4u];
   sum[lane]=a;
 }
 barrier();
 for(uint d=32u;d>0u;d>>=1u){
   if(lane<d)sum[lane]+=sum[lane+d];
   barrier();
 }
 precise float ms=sum[0]*INV+EPS;
 uint g=pb+1u+lane*4u;
 precise vec4 result=(m*det_rsqrt(ms))*vec4(P.v[g],P.v[g+1u],P.v[g+2u],P.v[g+3u]);
 if(ob<F.v.length())F.v[ob]=result;
}
"#;
    (id, s)
}
pub(crate) fn pipe(gpu: &mut Gpu, kernels: &mut Kernels, eps: f32) -> Result<PipelineId> {
    let c = gpu.caps();
    if c.max_work_group_invocations < 192
        || c.max_work_group_size[0] < 192
        || c.max_shared_memory_size < 3328
    {
        return Err(Error::Plan("pmix needs 192 lanes and 3328 bytes".into()));
    }
    let (id, s) = source(eps);
    gpu.pipeline(&id, &kernels.compiler.spirv(&s)?)
}
