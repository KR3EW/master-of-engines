//! Direct FP16 reads. One dispatch owns the pending write and, for routers,
//! both subsequent norms. The residual and the indexer's source stay F32.
use super::*;
use crate::prefill::half;
use crate::prefill::run::PfRegions;

// Force the original binary32 product to round before binary16, even
// at half ties. 2^-24 is the spacing immediately above 0.5 in FP32.
pub(crate) const ROUND: &str = r#"
uint x16(float y){
 uint b=floatBitsToUint(y), a=b&0x7fffffffu;
 uint h=(a-0x38000000u+4095u+((a>>13u)&1u))>>13u;
 precise float small=uintBitsToFloat(a)+0.5;
 if(a<0x38800000u)h=floatBitsToUint(small)-0x3f000000u;
 if(a>=0x477ff000u)h=a>0x7f800000u ? 0x7e00u : 0x7c00u;
 return ((b>>16u)&0x8000u)|h;
}
uint xpack(vec2 y){return x16(y.x)|(x16(y.y)<<16u);}
"#;

/// What the kernels' `x16` stores for `v`: nearest, ties to even, subnormal
/// halves kept, 65520 and above infinity, any NaN the quiet one of its sign.
/// Built on the class's own [`super::attn::f2h`], not on the shader's steps.
pub fn half(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7e00 | ((v.to_bits() >> 16) & 0x8000) as u16;
    }
    super::attn::f2h(v)
}

/// Modes: 0 read, 1 write+read, 2 up+read, 3 paired, 4 up+paired, 5 latent.
pub fn source(mode: u32) -> (String, String) {
    assert!(mode <= 5);
    let id = format!("pdense-x-v2-{mode}");
    let mut s = crate::kernelgen::header(256, true, &id).replacen(
        "#version 450",
        "#version 450\n#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require",
        1,
    );
    writeln!(s, "#define MODE {mode}").unwrap();
    s.push_str(&crate::mathfn::glsl());
    s.push_str(ROUND);
    s.push_str(
        r#"
#if MODE == 5
#define D 768u
#define S 1u
#else
#define D 3072u
#define S 3u
#endif
#if MODE == 3 || MODE == 4
#define R 2u
#else
#define R 1u
#endif
layout(std430,binding=2) buffer Out {uvec2 h[];} O;
layout(std430,binding=3) buffer Work {vec4 f[];} F;
layout(std430,binding=4) readonly buffer Params4 {uint p[];} P;
#define PF(i) uintBitsToFloat(P.p[i])
shared float mixed[R*D];
shared float sq[64u*R];
void main(){
 uint t=FIRST+gl_WorkGroupID.y+pc.p[15];
 if(t>=LIVE)return;
 uint lane=gl_LocalInvocationID.x;
 for(uint i=lane;i<D/4u;i+=256u){
  uint a=(pc.p[1]+t*D*S)/4u+i;
#if MODE != 5
  precise vec4 y0=F.f[a],y1=F.f[a+D/4u],y2=F.f[a+D/2u];
#if MODE==1 || MODE==2 || MODE==4
  uint wb=pc.p[8];
  precise vec4 u=F.f[(pc.p[6]+t*D)/4u+i];
#if MODE!=1
  u+=F.f[(pc.p[9]+t*D)/4u+i];
#endif
  y0=PF(wb)*y0+PF(wb+3u)*u;
  y1=PF(wb+1u)*y1+PF(wb+4u)*u;
  y2=PF(wb+2u)*y2+PF(wb+5u)*u;
  if(a+D/2u<F.f.length()){F.f[a]=y0;F.f[a+D/4u]=y1;F.f[a+D/2u]=y2;}
#endif
#endif
  for(uint j=0u;j<R;j++){
   uint b=j==0u?pc.p[5]:pc.p[11];
   precise vec4 z=vec4(0.0);
#if MODE==5
   z+=PF(b)*F.f[a];
#else
   z+=PF(b)*y0;z+=PF(b+1u)*y1;z+=PF(b+2u)*y2;
#endif
   for(uint k=0u;k<4u;k++)mixed[j*D+i*4u+k]=z[k];
  }
 }
 barrier();
 if(lane<64u*R){
  precise float v=0.0;
  for(uint i=(lane/64u)*D+(lane%64u);i<(lane/64u+1u)*D;i+=64u)v+=mixed[i]*mixed[i];
  sq[lane]=v;
 }
 barrier();
 for(uint step=32u;step>0u;step>>=1u){
  if(lane<64u*R && lane%64u<step)sq[lane]+=sq[lane+step];
  barrier();
 }
 for(uint j=0u;j<R;j++){
  uint b=j==0u?pc.p[5]:pc.p[11];
  precise float ms=sq[64u*j]*(1.0/float(D))+uintBitsToFloat(pc.p[13]);
  float scale=det_rsqrt(ms);
  for(uint i=lane;i<D/4u;i+=256u){
   precise vec4 y;
   for(uint k=0u;k<4u;k++)y[k]=(mixed[j*D+4u*i+k]*scale)*PF(b+S+4u*i+k);
   if(j+1u==R && pc.p[14]!=0u){uint w=(pc.p[12]+t*D)/4u+i;if(w<F.f.length())F.f[w]=y;}
   uint o=(j==0u?pc.p[3]:pc.p[4])/2u+t*(D/4u)+i;
   if(o<O.h.length())O.h[o]=uvec2(xpack(vec2(y.xy)),xpack(vec2(y.zw)));
  }
 }
}
"#,
    );
    (id, s)
}

/// The second half of z is private: router reads use just the first half.
pub(crate) fn address(r: PfRegions, cap: u32, stem: &str) -> Option<u32> {
    match stem {
        "router gate" | "router down" => Some(r.z.0),
        "qkv" | "indexer keys" => Some(r.z.0 + cap * 1536),
        "projections" | "w1" | "shared w1" => Some(r.read.0),
        "up" => Some(r.latent_normed.0),
        _ => None,
    }
}

/// Remove only the immediately preceding conversion of this exact input.
pub fn bind(pieces: &mut Vec<Piece>, buf: BufferId, word: u32, width: u32) -> Result<()> {
    let err = || Error::Plan("pdense_x expected X conversion before staged half product".into());
    let i = pieces.len().checked_sub(2).ok_or_else(err)?;
    if !matches!(&pieces[i].stage,Stage::Work(w) if w.label.ends_with(" f16 convert x") && w.buffers[1]==buf)
    {
        return Err(err());
    }
    let Stage::Work(w) = &mut pieces[i + 1].stage else {
        return Err(err());
    };
    if !word.is_multiple_of(4) || w.pc[5] != width {
        return Err(err());
    }
    w.buffers[1] = buf;
    w.pc[4] = word.checked_mul(2).ok_or_else(err)?;
    w.barrier_before = true;
    pieces.remove(i);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn read(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    r: PfRegions,
    buf: BufferId,
    params: BufferId,
    cap: u32,
    cost: &PfCost,
    label: &str,
    eps: f32,
    read: u32,
    second: Option<u32>,
    write: Option<(u32, bool)>,
    attn: bool,
    latent: bool,
    // With streams of halves: how the update of `write` lies.
    halves: Option<half::Update>,
) -> Result<Piece> {
    let mode = match (latent, second, write) {
        (true, None, None) => 5,
        (false, None, None) => 0,
        (false, None, Some((_, false))) => 1,
        (false, None, Some((_, true))) => 2,
        (false, Some(_), None) => 3,
        (false, Some(_), Some((_, true))) => 4,
        // The update of a dense layer has one part; only with halves is it left for the reader.
        (false, Some(_), Some((_, false))) if halves.is_some() => 4,
        _ => return Err(Error::Plan("invalid packed producer".into())),
    };
    let m = address(r, cap, if attn { "qkv" } else { "projections" }).unwrap();
    let first = if latent {
        r.latent_normed.0
    } else if second.is_some() {
        r.z.0
    } else {
        m
    };
    let pc = [
        0,
        if latent { r.latent } else { r.streams.0 },
        0,
        first,
        m,
        read,
        r.update.0,
        0,
        write.map_or(0, |v| v.0),
        r.shared.0,
        0,
        second.unwrap_or(0),
        r.read.0,
        eps.to_bits(),
        u32::from(attn),
        0,
    ];
    let c = gpu.caps();
    if c.max_shared_memory_size < 25088
        || c.max_work_group_invocations < 256
        || c.max_work_group_size[0] < 256
        || r.streams.1 != if halves.is_some() { 4608 } else { 9216 }
        || r.z.1 != 3072
        || r.read.1 != 3072
        || r.update.1 != 3072
        || r.shared.1 != 3072
        || r.latent_normed.1 != 768
        || !cap.is_multiple_of(4)
    {
        return Err(Error::Plan("pdense_x unsupported shape".into()));
    }
    let pipe = if let Some(update) = halves.filter(|_| !latent) {
        let parts = format_args!("direct x {mode} {update:?}");
        half::pipeline(gpu, kernels, parts, || half::read(mode, update))?
    } else {
        let parts = format_args!("direct x {mode}");
        made(gpu, kernels, parts, 0, || Ok(source(mode)))?
    };
    Ok(Piece::plain(
        work(
            format!("{label} packed read"),
            pipe,
            [params, buf, buf, params, params],
            pc,
            1,
            cap,
            cost.bytes(12. * 3072. * if halves.is_some() { 2. } else { 4. }),
            true,
        ),
        Live::Rows,
    ))
}
/// Keep the entire reference norm (including its tree) and change only
/// its final store. The workgroup owns all components of the packed pair.
pub fn post((id, src): (String, String)) -> Result<(String, String)> {
    let mut s = replace_once(
        &src,
        "#version 450",
        "#version 450\n#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require",
        "post extension",
    )?;
    if id.starts_with("pf-gdp-post/") {
        s = replace_once(
            &s,
            "void main() {",
            r#"layout(std430,binding=3) buffer Packed { uint x[]; } O;
shared float outH[DV];
void main() {"#,
            "post buffer",
        )?;
        s = replace_once(
            &s,
            "F.f[o] = o2;\n    }",
            r#"outH[lane] = o2;
    }
    barrier();
    if(lane < DV/2u){
        uint p = pc.p[12] + (n*pc.p[7]+h*DV)/2u+lane;
        O.x[p] = xpack(vec2(outH[2u*lane],outH[2u*lane+1u]));
    }"#,
            "post read-out",
        )?;
    } else if id.starts_with("pf-attn-prep/") {
        s = replace_once(
            &s,
            "void main() {",
            "shared float outH[D];\nvoid main() {",
            "indexer shared",
        )?;
        s = replace_once(&s, "LN_OUT(i) = t2;", "outH[i] = t2;", "indexer norm")?;
        let end = s
            .rfind('}')
            .ok_or_else(|| Error::Plan("indexer main".into()))?;
        s.insert_str(
            end,
            r#"    barrier();
    for(uint i=lane;i<D/2u;i+=LS){
        AWU.u[pc.p[14]+row*(D/2u)+i]=xpack(vec2(outH[2u*i],outH[2u*i+1u]));
    }
"#,
        );
    } else if id.starts_with("pf16/attn-divide/") {
        s = replace_once(
            &s,
            "void main() {",
            r#"layout(std430,binding=2) buffer Packed { uvec2 x[]; } O;
void main() {"#,
            "divide buffer",
        )?;
        s = replace_once(
            &s,
            r#"uint o = pc.p[12] + (pc.p[9] + u) * (AH * DA) + e * 4u;
    AW.a[o] = res.x;
    AW.a[o + 1u] = res.y;
    AW.a[o + 2u] = res.z;
    AW.a[o + 3u] = res.w;"#,
            r#"uint o = pc.p[12]/2u + (pc.p[9]+u)*(AH*DA/4u)+e;
    O.x[o]=uvec2(xpack(vec2(res.xy)),xpack(vec2(res.zw)));"#,
            "divide store",
        )?;
    } else {
        return Err(Error::Plan("unsupported pdense post".into()));
    }
    let pos = s
        .find("void main()")
        .ok_or_else(|| Error::Plan("missing post entry".into()))?;
    s.insert_str(pos, ROUND);
    Ok((format!("pdense-x-v2/{id}"), s))
}
pub(crate) fn post_pipe(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    parts: std::fmt::Arguments<'_>,
    src: impl FnOnce() -> Result<(String, String)>,
) -> Result<PipelineId> {
    let parts = format_args!("post {parts}");
    made(gpu, kernels, parts, 0, || post(src()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    // The shader's `x16`, line by line.
    fn x16(y: f32) -> u32 {
        let b = y.to_bits();
        let a = b & 0x7fff_ffff;
        let mut h = a
            .wrapping_sub(0x3800_0000)
            .wrapping_add(4095)
            .wrapping_add((a >> 13) & 1)
            >> 13;
        let small = f32::from_bits(a) + 0.5;
        if a < 0x3880_0000 {
            h = small.to_bits() - 0x3f00_0000;
        }
        if a >= 0x477f_f000 {
            h = if a > 0x7f80_0000 { 0x7e00 } else { 0x7c00 };
        }
        ((b >> 16) & 0x8000) | h
    }

    #[test]
    fn half_rounds_like_the_shader() {
        let check = |bits: u32| {
            for b in [bits, bits | 0x8000_0000] {
                let v = f32::from_bits(b);
                assert_eq!(u32::from(half(v)), x16(v), "{b:08x}");
                if !v.is_nan() {
                    // A second, arithmetic definition of the same rounding.
                    let want = moe_twin::pvariant::fp16(v);
                    let got = match half(v) & 0x7fff {
                        0x7c00 => f32::INFINITY.copysign(v),
                        _ => super::super::attn::h2f(half(v)),
                    };
                    assert_eq!(got.to_bits(), want.to_bits(), "{b:08x}");
                }
            }
        };
        // Every half, the midpoint to the next one, and both neighbours.
        for h in 0..0x7c00u16 {
            let lo = super::super::attn::h2f(h);
            let hi = if h == 0x7bff {
                65536.0
            } else {
                super::super::attn::h2f(h + 1)
            };
            let mid = (lo + hi) * 0.5;
            for v in [lo, mid] {
                for d in [-1i32, 0, 1] {
                    check((v.to_bits() as i32).saturating_add(d).max(0) as u32);
                }
            }
        }
        for b in (0..0x8000_0000u32).step_by(65_521) {
            check(b);
        }
        for b in [1, 0x7f7f_ffff, 0x7f80_0000, 0x7f80_0001, 0x7fc0_1234] {
            check(b);
        }
        assert_eq!(half(65519.996), 0x7bff);
        assert_eq!(half(65520.0), 0x7c00);
        assert_eq!(half(-0.0), 0x8000);
    }
}
