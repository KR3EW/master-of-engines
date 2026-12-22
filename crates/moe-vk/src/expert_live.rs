//! One workgroup handles a single expert item. Its multiplicity is uniform
//! across all invocations, including all barriers in the staged down pass.
use super::{Error, ExpertSource, KernelSrc, Result};

pub(super) fn specialize(src: ExpertSource, rows: u32) -> Result<ExpertSource> {
    let ExpertSource::Variant(src) = src else {
        return Err(Error::Plan("live rows require a variant kernel".into()));
    };
    let (head, body) = src
        .glsl
        .split_once("void main()")
        .ok_or_else(|| Error::Plan("missing expert entry point".into()))?;
    if !head.contains(&format!("#define R {rows}\n")) || body.contains("void main()") {
        return Err(Error::Plan("unexpected expert source".into()));
    }
    let id = format!("{}/live-{rows}", src.id);
    // Shared arrays stay at full capacity. Only the arithmetic loops,
    // register arrays and staging work shrink. Keep the sum order intact.
    let mut glsl = head.replace(&src.id, &id);
    for n in (1..=rows).rev() {
        glsl.push_str(&format!("\n#undef R\n#define R {n}\nvoid run{n}(){body}\n"));
    }
    glsl.push_str("void main(){\n uint m=T.t[pc.p[1]+gl_WorkGroupID.y*ITEM_WORDS+1u];\n");
    for n in 1..rows {
        glsl.push_str(&format!(" if(m=={n}u) run{n}(); else"));
    }
    glsl.push_str(&format!(" run{rows}();\n}}\n"));
    Ok(ExpertSource::Variant(KernelSrc { id, glsl }))
}

/// One lane per latent coordinate. No subgroup operations, no fixed wave.
pub const MIX_LANES: u32 = 768;
/// Squares of the mixed vector and the 64 logical reduction lanes.
pub const MIX_SHARED: u32 = (MIX_LANES + 64) * 4;

/// Check the wide mix before creating its pipeline.
pub fn check_mix(gpu: &crate::device::Gpu) -> Result<()> {
    let c = gpu.caps();
    if c.max_work_group_invocations < MIX_LANES
        || c.max_work_group_size[0] < MIX_LANES
        || c.max_shared_memory_size < MIX_SHARED
    {
        return Err(Error::Plan(
            "wide mix needs 768 lanes and 3328 bytes of shared memory".into(),
        ));
    }
    Ok(())
}

/// Reuse the slice kernel's definitions and deterministic math. Each lane
/// finishes one scalar, then the original 64 lanes sum their squares in the
/// same order. No read-after-write through the global work buffer.
pub fn wide_mix(eps_bits: u32) -> Result<KernelSrc> {
    let base = super::mix_norm_slices_glsl(MIX_LANES, 10, eps_bits, 32)?;
    let (head, _) = base
        .glsl
        .split_once("shared float sh[LS];")
        .ok_or_else(|| Error::Plan("mix source changed".into()))?;
    if !head.contains("#define LS 64\n") {
        return Err(Error::Plan("unexpected mix reduction width".into()));
    }
    let id = format!("mix-wide/e{eps_bits:08x}/ls{MIX_LANES}");
    let mut glsl = head
        .replace(&base.id, &id)
        .replace("#define LS 64\n", "#define LS 768\n");
    glsl.push_str(
        r#"
shared float square[LATENT];
shared float partial[64];
void main() {
    uint i=gl_LocalInvocationID.x;
    uint row=FIRST+gl_WorkGroupID.y;
    uint mb=pc.p[1]+row*(2u+2u*TOPK);
    uint n=min(T.t[mb],TOPK);
    precise float acc=0.0;
    for(uint k=0u;k<n;k++) {
        uint slot=T.t[mb+2u+2u*k];
        uint base=pc.p[2]+slot*NSLICES*LATENT+i;
        precise float z=0.0;
        for(uint s=0u;s<NSLICES;s++) z+=Z.z[base+s*LATENT];
        precise float term=uintBitsToFloat(T.t[mb+3u+2u*k])*z;
        acc+=term;
    }
    precise float mixv=0.0;
    precise float scaled=PF(pc.p[6])*acc;
    mixv+=scaled;
    uint at=pc.p[3]+row*LATENT+i;
    if(at<uint(F.f.length())) F.f[at]=mixv;
    precise float sq=mixv*mixv;
    square[i]=sq;
    barrier();
    if(i<64u) {
        precise float sum=0.0;
        for(uint j=i;j<LATENT;j+=64u) sum+=square[j];
        partial[i]=sum;
    }
    barrier();
    for(uint s=32u;s>0u;s>>=1u) {
        if(i<s) partial[i]+=partial[i+s];
        barrier();
    }
    precise float mean=partial[0]*M_INV_D;
    precise float ms=mean+M_EPS;
    precise float v=mixv*det_rsqrt(ms);
    precise float o=v*PF(pc.p[6]+1u+i);
    uint ob=pc.p[4]+row*pc.p[5]+i;
    if(ob<uint(F.f.length())) F.f[ob]=o;
}
"#,
    );
    Ok(KernelSrc { id, glsl })
}
