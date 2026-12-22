//! Whole logit rows for wide passes: a lane keeps the activations of its block
//! in registers and takes several matrix rows past them. The standard kernel
//! loads them again for every matrix row. Lanes per row, the order of every sum
//! and the tree are those of the standard kernel, so a logit keeps its bits.
use super::{
    DECODE_FUNCTIONS, HEAD_GW, HEAD_LPR, HEAD_LS, HeadLayout, LOGITS_BUFFERS, Result, WeightFormat,
    decoder, def, header,
};
use crate::{Error, requires::Requires, variant::rig::KernelSrc};

/// Matrix rows a lane takes.
pub(crate) const ROWS: u32 = 4;
/// Partial sums of eight rows of the pass.
pub const NEEDS: Requires = Requires {
    shared_bytes: HEAD_LS * ROWS * 8 * 4,
    ..Requires::NONE
};

/// Workgroups of a unit; a unit holds the matrix rows it always held.
pub(crate) fn x_groups() -> u32 {
    HEAD_GW / ROWS
}

/// Same bindings, push constants and units as the standard kernel for all rows.
pub(crate) fn kernel(
    l: &HeadLayout,
    format: WeightFormat,
    rows: u32,
    strict: bool,
) -> Result<KernelSrc> {
    if !matches!(rows, 4 | 8) || l.dim == 0 || !l.dim.is_multiple_of(32) {
        return Err(Error::Plan(format!("wide head: {rows} rows")));
    }
    let id = format!(
        "head-logits/{}/{}/r{rows}/all/keep{ROWS}/{}",
        format.name(),
        l.name(),
        if strict { "strict" } else { "fast" }
    );
    let mut s = header(HEAD_LS, strict, &id);
    s.push_str(&l.defines());
    def(&mut s, "R", rows);
    def(&mut s, "G", ROWS);
    def(&mut s, "NBLK", l.dim / 32);
    def(&mut s, "BITS", format.bits());
    def(&mut s, "CODE_WORDS", format.code_words(l.dim));
    def(&mut s, "ROW_WORDS", format.row_words(l.dim));
    def(&mut s, "LPR", HEAD_LPR);
    def(&mut s, "GW", x_groups());
    def(&mut s, "AHEAD", 1);
    s.push_str(LOGITS_BUFFERS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(format));
    s.push_str(BODY);
    Ok(KernelSrc { id, glsl: s })
}

const BODY: &str = r#"
shared float sh[LS * G * R];
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint q = lane & (LPR - 1u);
    uint sub = lane / LPR;
    uint unit = FIRST + gl_WorkGroupID.y;
    // Rows sub, sub + LS / LPR, ... of the group.
    uint r0 = (unit * GW + gl_WorkGroupID.x) * G * (LS / LPR) + sub;
    uint nrows = pc.p[1];
    uint m = max(LIVE, 1u);
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
    uint so = sub * LPR;
    for (uint h = 0u; h < R; h += 4u) {
        PREC float acc[G * 4];
        for (uint e = 0u; e < G * 4u; e++) acc[e] = 0.0;
        for (uint k = q; k < NBLK; k += LPR) {
            vec4 xr[32];
            for (uint n = 0u; n < 4u; n++) {
                for (uint j = 0u; j < 8u; j++) xr[n * 8u + j] = X.x[xb[h + n] + k * 8u + j];
            }
            for (uint g = 0u; g < G; g++) {
                // Rows past the end recompute the last one and are not stored.
                uint cb = pc.p[2] + min(r0 + g * (LS / LPR), nrows - 1u) * ROW_WORDS;
                for (uint i = 0u; i < BITS; i++) blk[i] = W.w[cb + k * BITS + i];
                PREC vec4 t[4];
                for (uint n = 0u; n < 4u; n++) t[n] = vec4(0.0);
                for (uint j = 0u; j < 8u; j++) {
                    vec4 v = DEC4(0u, j);
                    for (uint n = 0u; n < 4u; n++) {
                        PREC vec4 prod = v * xr[n * 8u + j];
                        t[n] += prod;
                    }
                }
                float sc = BLOCK_SCALE(cb + CODE_WORDS, k);
                for (uint n = 0u; n < 4u; n++) {
                    PREC float s01 = t[n].x + t[n].y;
                    PREC float s23 = t[n].z + t[n].w;
                    PREC float blocksum = s01 + s23;
                    PREC float scaled = sc * blocksum;
                    acc[g * 4u + n] += scaled;
                }
            }
        }
        for (uint g = 0u; g < G; g++) {
            for (uint n = 0u; n < 4u; n++) sh[(so + q) * G * R + g * R + h + n] = acc[g * 4u + n];
        }
    }
    barrier();
    for (uint s = LPR >> 1u; s > 0u; s >>= 1u) {
        if (q < s) {
            for (uint e = 0u; e < G * R; e++) sh[(so + q) * G * R + e] += sh[(so + q + s) * G * R + e];
        }
        barrier();
    }
    if (q >= G) return;
    uint row = r0 + q * (LS / LPR);
    if (row >= nrows) return;
    for (uint n = 0u; n < min(uint(R), m); n++) {
        Y.y[pc.p[6] + n * pc.p[7] + pc.p[8] + row] = floatBitsToUint(sh[so * G * R + q * R + n]);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_unit_keeps_its_rows() -> Result<()> {
        let mut kernels = crate::kernels::for_test("a_unit_keeps_its_rows");
        assert_eq!(x_groups() * ROWS, HEAD_GW);
        const { assert!(HEAD_LPR >= ROWS) };
        for stage in [4, 8] {
            let l = HeadLayout {
                vocab: 262_144,
                dim: 3072,
                cap: 1024,
                stage,
            };
            let k = kernel(&l, WeightFormat::int_e4m4(6), stage, true)?;
            assert!(crate::requires::scan_glsl(&k.glsl).within(NEEDS));
            if let Some(kernels) = &mut kernels {
                kernels.compiler.spirv(&k.glsl)?;
            }
        }
        Ok(())
    }
}
