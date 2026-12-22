//! Two rounds of exact radix refinement over 1024-position slices. The final
//! count and compact use the same slicing and preserve ascending position.
use super::{AttnLayout, IdxKernel, SCAN};
use crate::error::{Error, Result};

/// The physical page table stays unchanged. All CC entries and the score
/// stride keep their original allocation; only the number of used CC pairs
/// and the number of positions assigned to each workgroup change.
pub fn source(
    k: IdxKernel,
    l: &AttnLayout,
    strict: bool,
    blocked: bool,
) -> Result<(String, String)> {
    let id = k.id(l, strict);
    let mut text = k.glsl(l, strict);
    if !blocked {
        return Ok((id, text));
    }
    if k == IdxKernel::Score || l.page != 256 {
        return Err(Error::Plan(
            "blocked selection needs 256-token pages".into(),
        ));
    }
    let name = format!("{id}/block1024");
    let row_loop = "for (uint r = 0u; r < LIVE; r++) {";
    if text.matches(row_loop).count() != 1 || !text.contains("#define PAGE 256\n") {
        return Err(Error::Plan("blocked selection: source mismatch".into()));
    }
    text = text
        .replace(&id, &name)
        .replace("#define PAGE 256\n", "#define PAGE 1024\n")
        .replace(
            row_loop,
            "for (uint r = gl_WorkGroupID.x; r < LIVE; r += gl_NumWorkGroups.x) {",
        );
    if k != IdxKernel::Compact {
        if text.matches(SCAN).count() != 1 {
            return Err(Error::Plan("blocked selection: scan mismatch".into()));
        }
        text = text.replace(SCAN, PARALLEL);
    }
    Ok((name, text))
}

// Inclusive suffix of the 64 bin groups; exactly one lane straddles the
// requested rank. Keep the two buffers separate across each barrier.
const PARALLEL: &str = r#"
shared uint bins[2*LS];
shared uint g_digit;
shared uint g_above;
void findRank(uint hb,uint need) {
 uint lane=gl_LocalInvocationID.x,base=lane*32u;
 uint localCount=0u;
 for(uint j=0u;j<32u;++j) localCount+=H.h[hb+base+j];
 bins[lane]=localCount;
 barrier();
 uint src=0u;
 for(uint d=1u;d<LS;d*=2u){
    uint v=bins[src+lane];
    if(lane+d<LS) v+=bins[src+lane+d];
    src^=LS;
    bins[src+lane]=v;
    barrier();
 }
 uint total=bins[src+lane],above=total-localCount;
 if(above<need && total>=need){
    for(int j=31;j>=0;--j){
        uint count=H.h[hb+base+uint(j)];
        if(above+count>=need){g_digit=base+uint(j);g_above=above;break;}
        above+=count;
    }
 }
 barrier();
}
#define SCAN(hb,need) findRank(hb,need);
"#;
