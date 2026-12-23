//! Products for eight rows of the pass in one go.
//!
//! The wave tiles ([`super::wave_tile`]) give every lane a whole block of 32
//! columns. For four rows of the pass its activations fill 128 registers, for
//! eight they do not fit, so those kernels run twice and decode every code
//! twice; and with 252 registers only a few waves are in flight.
//!
//! Here four lanes share a block. The standard sum of a block has four chains,
//! one per column modulo four: each lane computes one of them for all eight
//! rows, from 64 activations. The lanes keep the rows in different places
//! (place `i` of lane `c` holds row `i ^ c`), so that the two steps of the
//! tree over the four chains exchange fixed registers, and afterwards every
//! lane holds the sums of two rows only. Chains, scales, blocks, the order of
//! every sum and the tree over the 32 places of a matrix row are those of the
//! standard plans: the same additions of the same pairs.
//!
//! One wave of 64 lanes takes `G` matrix rows: sixteen blocks at a time, first
//! the places 0 to 15 of the standard plan, then 16 to 31.
use super::{
    DECODE_FUNCTIONS, PROD_BUFFERS, PROD_EPILOGUE, ProdKey, RT_WORDS, Result, decoder, def,
    epilogue_defs, header, mathfn,
};
use crate::Error;
use crate::requires::{Requires, ops};

/// Rows of the pass these kernels are for.
pub const ROWS: u32 = 8;
/// Lanes of the wave they need.
pub const WAVE: u32 = 64;
/// What they need.
pub const NEEDS: Requires = Requires {
    min_subgroup: WAVE,
    subgroup_ops: ops::BASIC | ops::SHUFFLE | ops::QUAD | ops::BALLOT,
    ..Requires::NONE
};
/// The extensions of [`BODY`], behind the version line.
pub const EXTENSIONS: &str = "#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require\n#extension GL_KHR_shader_subgroup_quad : require\n#extension GL_KHR_shader_subgroup_ballot : require\n";

/// The geometry: a wave tile of `g` matrix rows per workgroup.
pub fn variant(g: u32) -> crate::variant::dense::DenseVariant {
    crate::variant::dense::DenseVariant::Tile {
        g,
        shuffle: true,
        rowvec: false,
        fma: false,
        word: false,
        bfe: true,
        w32: false,
    }
}

/// The kernel of `p`; `lanes` per matrix row of the plan (64, or 32 for the narrow one).
pub(crate) fn source(p: &ProdKey, id: &str, lanes: u32) -> Result<String> {
    let g = p.variant.rows_per_group(p.rows);
    if p.rows != ROWS || !matches!(g, 4 | 8) || !matches!(lanes, 32 | 64) {
        return Err(Error::Plan(format!(
            "quad product: {} rows, {g} matrix rows per workgroup, {lanes} lanes per row",
            p.rows
        )));
    }
    if !matches!(p.format.code, crate::kernelgen::Code::Int(_)) {
        return Err(Error::Plan("quad product: integer codes only".into()));
    }
    let mut s = header(WAVE, p.strict, id).replacen(
        "#version 450\n",
        &format!("#version 450\n{EXTENSIONS}"),
        1,
    );
    def(&mut s, "R", p.rows);
    def(&mut s, "G", g);
    def(&mut s, "LPR", lanes);
    def(&mut s, "NBLK", p.cols / 32);
    def(&mut s, "BITS", p.format.bits());
    def(&mut s, "CODE_WORDS", p.format.code_words(p.cols));
    def(&mut s, "ROW_WORDS", p.format.row_words(p.cols));
    def(&mut s, "AHEAD", 1);
    def(&mut s, "RT_WORDS", RT_WORDS);
    epilogue_defs(&mut s, p.epilogue)?;
    s.push_str(PROD_BUFFERS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(p.format));
    s.push_str(&mathfn::glsl());
    s.push_str("\nvoid main() {\n    uint nrows = pc.p[1];\n    uint r0 = (FIRST + gl_WorkGroupID.y) * G;\n");
    s.push_str(BODY);
    s.push_str(PROD_EPILOGUE);
    s.push_str("}\n");
    Ok(s)
}

/// Needs `nrows` and the first matrix row `r0`; leaves `acc`, `lane` and `row` for the epilogue
/// and returns in the lanes that have none. Vectors run over four rows of the pass. The one
/// product and its sum stand on two lines of their own.
pub(crate) const BODY: &str = r#"
    uint lane = gl_SubgroupInvocationID;
    uint c = lane & 3u;
    uint u = lane >> 2u;
    uint m = max(LIVE, 1u);
    int shift = int(c * BITS);
    uint xb[8];
    for (uint i = 0u; i < 8u; i++) xb[i] = (pc.p[4] + min(i ^ c, m - 1u) * pc.p[5]) >> 2u;
    // Sums of the rows c and c + 4 of the pass, for every matrix row.
    PREC float sum[2 * G];
    for (uint half_ = 0u; half_ < 2u; half_++) {
        PREC float low[2 * G];
        PREC float high[2 * G];
        for (uint e = 0u; e < 2 * G; e++) { low[e] = 0.0; high[e] = 0.0; }
        for (uint s = 0u; s < NBLK; s += 32u) {
            uint k = s + half_ * 16u + u;
            if (k < NBLK) {
                vec4 x[16];
                for (uint h = 0u; h < 2u; h++)
                    for (uint j = 0u; j < 8u; j++)
                        for (uint i = 0u; i < 4u; i++)
                            x[h * 8u + j][i] = XV.x[xb[h * 4u + i] + k * 8u + j][c];
                for (uint g = 0u; g < G; g++) {
                    // Rows past the end of the matrix recompute its last row;
                    // their results are never stored.
                    uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
                    uint code[BITS];
                    for (uint i = 0u; i < BITS; i++) code[i] = W.w[cb + k * BITS + i];
                    PREC vec4 t[2];
                    t[0] = vec4(0.0);
                    t[1] = vec4(0.0);
                    for (uint j = 0u; j < 8u; j++) {
                        // Four neighbouring codes, one for each lane.
                        uint at = j * 4u * BITS;
                        uint w = at >> 5u, o = at & 31u;
                        uint four = code[w] >> o;
                        if (o + 4u * BITS > 32u) four |= code[w + 1u] << (32u - o);
                        vec4 v = vec4(float(bitfieldExtract(int(four), shift, int(BITS))));
                        for (uint h = 0u; h < 2u; h++) {
                            PREC vec4 prod = v * x[h * 8u + j];
                            t[h] += prod;
                        }
                    }
                    float sc = BLOCK_SCALE(cb + CODE_WORDS, k);
                    for (uint e = 0u; e < 2u; e++) {
                        PREC float o1 = subgroupQuadSwapHorizontal(t[e].y);
                        PREC float o3 = subgroupQuadSwapHorizontal(t[e].w);
                        PREC float near = t[e].x + o1;
                        PREC float far = t[e].z + o3;
                        PREC float o2 = subgroupQuadSwapVertical(far);
                        PREC float blocksum = near + o2;
                        PREC float scaled = sc * blocksum;
                        if (LPR == 64u && (s & 32u) != 0u) high[2u * g + e] += scaled;
                        else low[2u * g + e] += scaled;
                    }
                }
            }
        }
        for (uint e = 0u; e < 2 * G; e++) {
            PREC float v = low[e];
            if (LPR == 64u) v += high[e];
            if (half_ == 0u) sum[e] = v;
            else sum[e] += v;
        }
    }
    for (uint st = 32u; st > 2u; st >>= 1u)
        for (uint e = 0u; e < 2 * G; e++) {
            PREC float o = subgroupShuffleXor(sum[e], st);
            sum[e] += o;
        }
    PREC float acc[R];
    for (uint g = 0u; g < G; g++)
        for (uint h = 0u; h < 2u; h++) {
            float s = sum[2u * g + h];
            float a0 = subgroupBroadcast(s, 0u);
            float a1 = subgroupBroadcast(s, 1u);
            float a2 = subgroupBroadcast(s, 2u);
            float a3 = subgroupBroadcast(s, 3u);
            if (lane == g) {
                acc[4u * h] = a0;
                acc[4u * h + 1u] = a1;
                acc[4u * h + 2u] = a2;
                acc[4u * h + 3u] = a3;
            }
        }
    uint row = r0 + lane;
    if (lane >= G || row >= nrows) return;
"#;

#[cfg(test)]
mod tests {
    use super::super::Epilogue;
    use super::*;
    use crate::kernelgen::{RowPlan, WeightFormat};
    use crate::variant::dense::DenseVariant;

    #[test]
    fn quads_translate_and_declare_their_needs() -> Result<()> {
        let mut kernels = crate::kernels::for_test("quads_translate_and_declare_their_needs");
        for (_, variant) in DenseVariant::waves() {
            for (bits, cols, lanes) in [
                (5, 768, 32),
                (6, 1536, 32),
                (5, 3072, 64),
                (8, 3072, 64),
                (6, 4096, 64),
                (5, 12288, 64),
            ] {
                let mut p = ProdKey {
                    format: WeightFormat::int_e4m4(bits),
                    cols,
                    rows: ROWS,
                    plan: RowPlan::WIDE,
                    strict: true,
                    epilogue: Epilogue::Store,
                    variant,
                };
                let glsl = source(&p, "test", lanes)?;
                assert!(crate::requires::scan_glsl(&glsl).within(NEEDS));
                assert_eq!(glsl.matches("PREC vec4 prod = v * ").count(), 1);
                if let Some(kernels) = &mut kernels {
                    kernels.compiler.spirv(&glsl)?;
                }
                p.rows = 4;
                assert!(source(&p, "test", lanes).is_err());
            }
        }
        Ok(())
    }
}
