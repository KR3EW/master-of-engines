use super::*;
use crate::device::BufferId;
use crate::prefill::ops::{Live, PfCost, Piece, work};

/// The reduction is the original 64-lane tree even with 256 workers.
pub fn source(eps: f32) -> (String, String) {
    let id = format!("stream-write-read-{:08x}", eps.to_bits());
    let mut s = header(256, true, &id);
    hexdef(&mut s, "M_EPS", eps);
    hexdef(&mut s, "M_INV_D", 1.0 / 3072.0);
    s.push_str(&mathfn::glsl());
    s.push_str(
        r#"
layout(std430,binding=3) buffer Work { float f[]; } F;
layout(std430,binding=4) readonly buffer Params4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
shared float mixed[3072];
shared float sq[64];
void main(){
    uint row=FIRST+gl_WorkGroupID.y+pc.p[15];
    if(row>=LIVE)return;
    uint lane=gl_LocalInvocationID.x;
    uint xb=pc.p[1]+row*pc.p[2];
    uint ob=pc.p[3]+row*pc.p[4];
    uint ub=pc.p[6]+row*pc.p[7];
    uint wb=pc.p[8];
    for(uint i=lane;i<3072u;i+=256u){
        float u=F.f[ub+i];
        precise float m=0.0;
        for(uint s=0u;s<3u;s++){
            uint a=xb+s*3072u+i;
            precise float x=PF(wb+s)*F.f[a]+PF(wb+3u+s)*u;
            if(a<F.f.length())F.f[a]=x;
            m+=PF(pc.p[5]+s)*x;
        }
        mixed[i]=m;
    }
    barrier();
    if(lane<64u){
        precise float sum=0.0;
        for(uint i=lane;i<3072u;i+=64u)sum+=mixed[i]*mixed[i];
        sq[lane]=sum;
    }
    barrier();
    for(uint d=32u;d>0u;d>>=1u){
        if(lane<d)sq[lane]+=sq[lane+d];
        barrier();
    }
    precise float ms=sq[0]*M_INV_D+M_EPS;
    float scale=det_rsqrt(ms);
    for(uint i=lane;i<3072u;i+=256u){
        precise float y=(mixed[i]*scale)*PF(pc.p[5]+3u+i);
        if(ob+i<F.f.length())F.f[ob+i]=y;
    }
}
"#,
    );
    (id, s)
}

/// After an up-projection the next read consumes the sum, never the
/// intermediate update. Add it with the original f32 rounding.
pub fn combined(eps: f32, add: bool, wide: bool) -> (String, String) {
    let (id, mut s) = source(eps);
    if add {
        s = s.replace(
            "float u=F.f[ub+i];",
            "precise float u=F.f[ub+i]+F.f[pc.p[9]+row*pc.p[10]+i];",
        );
    }
    if wide {
        s = s.replace("float f[];", "vec4 f[];");
        let begin = s.find("    for(uint i=lane;i<3072u").unwrap();
        let end = s[begin..].find("    barrier();").unwrap() + begin;
        let body = r#"    for(uint i=lane;i<768u;i+=256u){
        precise vec4 u=F.f[(ub>>2u)+i];
#if ADD == 1
        u+=F.f[((pc.p[9]+row*pc.p[10])>>2u)+i];
#endif
        precise vec4 m=vec4(0.0);
        uint a=(xb>>2u)+i;
        vec4 x0=F.f[a],x1=F.f[a+768u],x2=F.f[a+1536u];
        precise vec4 y0=PF(wb)*x0+PF(wb+3u)*u;
        precise vec4 y1=PF(wb+1u)*x1+PF(wb+4u)*u;
        precise vec4 y2=PF(wb+2u)*x2+PF(wb+5u)*u;
        F.f[a]=y0;F.f[a+768u]=y1;F.f[a+1536u]=y2;
        m+=PF(pc.p[5])*y0;
        m+=PF(pc.p[5]+1u)*y1;
        m+=PF(pc.p[5]+2u)*y2;
        for(uint j=0u;j<4u;j++)mixed[4u*i+j]=m[j];
    }
"#;
        s.replace_range(
            begin..end,
            &format!("#define ADD {}\n{body}", u32::from(add)),
        );
        let begin = s.rfind("    for(uint i=lane;i<3072u").unwrap();
        s.truncate(begin);
        s.push_str(
            r#"    for(uint i=lane;i<768u;i+=256u){
        precise vec4 y;
        for(uint j=0u;j<4u;j++) y[j]=(mixed[4u*i+j]*scale)*PF(pc.p[5]+3u+4u*i+j);
        F.f[(ob>>2u)+i]=y;
    }
}
"#,
        );
    }
    (
        format!("{id}/add{}-v{}", u32::from(add), if wide { 4 } else { 1 }),
        s,
    )
}

fn pipe(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    eps: f32,
    add: bool,
    wide: bool,
) -> Result<crate::device::PipelineId> {
    let c = gpu.caps();
    if c.max_shared_memory_size < 12544
        || c.max_work_group_invocations < 256
        || c.max_work_group_size[0] < 256
    {
        return Err(Error::Plan(
            "stream needs 256 threads and 12544 shared bytes".into(),
        ));
    }
    let (id, s) = if add || wide {
        combined(eps, add, wide)
    } else {
        source(eps)
    };
    gpu.pipeline(&id, &kernels.compiler.spirv(&s)?)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn piece(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    label: &str,
    eps: f32,
    buf: BufferId,
    params: BufferId,
    streams: (u32, u32),
    out: (u32, u32),
    update: (u32, u32),
    read: u32,
    write: u32,
    rows: u32,
    cost: &PfCost,
    shared: Option<(u32, u32)>,
    wide: bool,
) -> Result<Piece> {
    let (a, b) = shared.unwrap_or_default();
    if wide
        && [a, b, streams.0, streams.1, out.0, out.1, update.0, update.1]
            .iter()
            .any(|&v| v % 4 != 0)
    {
        return Err(Error::Plan("unaligned vec4 stream".into()));
    }
    let pc = [
        0, streams.0, streams.1, out.0, out.1, read, update.0, update.1, write, a, b, 0, 0, 0, 0, 0,
    ];
    Ok(Piece::plain(
        work(
            format!("{label} write-read"),
            pipe(gpu, kernels, eps, shared.is_some(), wide)?,
            [params, buf, buf, params, params],
            pc,
            1,
            rows,
            cost.bytes((if shared.is_some() { 10.0 } else { 9.0 }) * 3072.0 * 4.0),
            true,
        ),
        Live::Rows,
    ))
}

use crate::device::PipelineId;
use crate::kernelgen::WeightFormat;
use crate::prefill::{f16, kern::PfEpilogue};
use crate::trunkgen::TrunkKey;
use moe_twin::trunk::{read_ref, write_ref};
const D: u32 = 3072;
const K: u32 = 1536;

fn submit(
    gpu: &mut Gpu,
    pipe: PipelineId,
    buffers: [BufferId; 6],
    pc: [u32; 16],
    grid: [u32; 3],
    ends: [u32; 6],
) -> Result<f64> {
    let d = Dispatch {
        kernel: 0,
        buffers,
        pc,
        grid,
    };
    let spans: Vec<_> = ends
        .iter()
        .enumerate()
        .map(|(i, &n)| Span::read(i, 0, n.into()))
        .collect();
    check_spans(gpu, &d, &spans, "stream")?;
    let st = gpu.run_once(&[vec![Cmd::Dispatch {
        pipeline: pipe,
        buffers,
        pc,
        grid: GridSrc::Fixed(grid),
    }]])?;
    if st.seconds.len() != 1 || gpu.guard_faults() != 0 {
        return Err(Error::Check("guard or fence count".into()));
    }
    Ok(st.seconds[0])
}

/// Time both tails including W and X conversion and the output product.
/// Compare the product with the unmodified device-f16 path and all stream
/// arithmetic with the CPU twin applied to that product.
pub fn probe(gpu: &mut Gpu, kernels: &mut Kernels, short: bool) -> Result<()> {
    let max = if short { 16 } else { 2048 };
    let mut ledger = Ledger {
        limit: 7 << 30,
        ..Ledger::search()
    };
    let mut alloc = |words: u32| ledger.create(gpu, u64::from(words) * 4, false);
    let ctl = alloc(8)?;
    let buf = alloc(5 * D * max)?;
    let pb = alloc(D + 9)?;
    let wb = alloc(K * D / 2)?;
    let wh = alloc(K * D / 2)?;
    let xb = alloc(max * K)?;
    let xh = alloc(max * K / 2)?;
    let par = crate::synth::random_vec((D + 9) as usize, 0.5, 26);
    let x = crate::synth::random_vec((K * max) as usize, 0.5, 27);
    gpu.write_f32(pb, 0, &par)?;
    gpu.write_f32(xb, 0, &x)?;
    let fused = pipe(gpu, kernels, 1e-5, false, false)?;
    let read = crate::trunk::pipeline(
        gpu,
        kernels,
        &TrunkKey::Read {
            d: D,
            streams: 3,
            eps_bits: 1e-5f32.to_bits(),
        },
    )?;
    let mut cvw = read;
    let mut cvx = read;
    let mut products = [read; 2];
    let v = f16::DENSE_WHX;
    if !short {
        let m = crate::synth::random_matrix(WeightFormat::BF16, D, K, 896);
        if m.words.len() != (K * D / 2) as usize {
            return Err(Error::Range("expected packed BF16".into()));
        }
        gpu.write_u32(wb, 0, &m.words)?;
        let (id, s) = f16::cvt_glsl(WeightFormat::BF16, K)?;
        cvw = f16::pipeline(gpu, kernels, &id, &s, 0)?;
        let (id, s) = f16::cvtx_glsl()?;
        cvx = f16::pipeline(gpu, kernels, &id, &s, 0)?;
        for (i, e) in [
            PfEpilogue::Write {
                streams: 3,
                d: D,
                store_update: true,
            },
            PfEpilogue::Store,
        ]
        .iter()
        .enumerate()
        {
            let (id, s) = f16::dense_glsl(&v, WeightFormat::BF16, K, e)?;
            products[i] = f16::pipeline(gpu, kernels, &id, &s, v.subgroup)?;
        }
    }
    let convert = |gpu: &mut Gpu, n: u32| {
        let mut pc = [0; 16];
        pc[1] = n;
        submit(
            gpu,
            cvw,
            [ctl, wb, wh, wh, pb, pb],
            pc,
            [(n * K / 32).div_ceil(256), 1, 1],
            [8, n * K / 2, 0, n * K / 2, 0, 0],
        )
    };
    if !short {
        gpu.write_u32(ctl, 0, &[1, 1, 1, 0, 1, 1, 0, 0])?;
        for n in [192, 384, 768, 1536, 3072] {
            let a = convert(gpu, n)?;
            let b = convert(gpu, n)?;
            println!("{}", json!({"w_rows":n,"seconds":[a,b]}));
            if 2.0 * a.max(b) >= 0.099 {
                return Err(Error::Check("weight growth denied".into()));
            }
        }
    }
    for n in if short {
        vec![1, 2, 4, 8, 16]
    } else {
        vec![128, 256, 512, 1024, 2048]
    } {
        let size = n * D;
        let orig = crate::synth::random_vec((3 * size) as usize, 0.5, 65);
        let mut update = crate::synth::random_vec(size as usize, 0.5, 62);
        let mut expected = Vec::new();
        let mut longest = 0f64;
        gpu.write_u32(ctl, 0, &[1, 1, 1, 0, D / v.tm(), n, 0, 0])?;
        for round in 0..if n == max { 10 } else { 2 } {
            for which in [round % 2, 1 - round % 2] {
                let mut times = Vec::new();
                gpu.write_f32(buf, 0, &orig)?;
                gpu.write_f32(
                    buf,
                    u64::from(3 * size),
                    &vec![f32::NAN; (2 * size) as usize],
                )?;
                if short {
                    gpu.write_f32(buf, u64::from(3 * size), &update)?;
                    if which == 0 {
                        let mut streams = orig.clone();
                        apply(&mut streams, &update, &par);
                        gpu.write_f32(buf, 0, &streams)?;
                    }
                } else {
                    times.push(convert(gpu, D)?);
                    let mut pc = [0; 16];
                    pc[1] = n * K / 8;
                    times.push(submit(
                        gpu,
                        cvx,
                        [ctl, xb, xb, xh, pb, pb],
                        pc,
                        [(n * K / 8).div_ceil(256), 1, 1],
                        [8, 0, n * K, n * K / 2, 0, 0],
                    )?);
                    let pc = [0, D, 0, 0, 0, K, 3 * size, D, 0, 0, 0, 3 * D, 0, 0, 0, 0];
                    times.push(submit(
                        gpu,
                        products[which],
                        [ctl, wh, xh, buf, pb, pb],
                        pc,
                        [n.div_ceil(v.tn()), D.div_ceil(v.tm()), 1],
                        [8, K * D / 2, n * K / 2, 4 * size, 6, 0],
                    )?);
                }
                let pc = [
                    0,
                    0,
                    3 * D,
                    4 * size,
                    D,
                    6,
                    3 * size,
                    D,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                ];
                times.push(submit(
                    gpu,
                    [read, fused][which],
                    [ctl, pb, buf, buf, pb, pb],
                    pc,
                    [1, n, 1],
                    [8, 0, 0, 5 * size, D + 9, 0],
                )?);
                let got = gpu.read_f32(buf, 0, (5 * size) as usize)?;
                if expected.is_empty() {
                    update.copy_from_slice(&got[(3 * size) as usize..(4 * size) as usize]);
                    if update.iter().any(|x| !x.is_finite()) {
                        return Err(Error::Check("nonfinite update".into()));
                    }
                    let mut streams = orig.clone();
                    apply(&mut streams, &update, &par);
                    expected.extend_from_slice(&streams);
                    expected.extend_from_slice(&update);
                    for row in streams.as_chunks::<9216>().0 {
                        expected.extend(read_ref(row, D as usize, &par[6..9], &par[9..], 1e-5));
                    }
                }
                verify("streams/update/read", &got, &expected)?;
                for &s in &times {
                    longest = longest.max(s);
                }
                println!(
                    "{}",
                    json!({"stream":true,"rows":n,"round":round,"fused":which==1,"exact":true,"seconds":times})
                );
            }
        }
        if 2.0 * longest >= 0.099 {
            return Err(Error::Check("stream growth denied".into()));
        }
    }
    for b in [ctl, buf, pb, wb, wh, xb, xh] {
        ledger.destroy(gpu, b);
    }
    println!(
        "{}",
        json!({"stream_peak":ledger.peak,"guard_faults":gpu.guard_faults()})
    );
    Ok(())
}
fn apply(dst: &mut [f32], update: &[f32], p: &[f32]) {
    for (x, u) in dst
        .as_chunks_mut::<9216>()
        .0
        .iter_mut()
        .zip(update.as_chunks::<3072>().0)
    {
        write_ref(x, &p[..3], &p[3..6], u);
    }
}
