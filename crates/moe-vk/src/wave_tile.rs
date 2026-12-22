//! Products by whole waves: 32 lanes keep the activations of a block of
//! columns in registers and take several matrix rows past them.
//!
//! The tile kernels load an activation again for every one, two or four matrix
//! rows and add their partial sums through workgroup memory. Here one load
//! serves `G` matrix rows and the tree runs by shuffles. Lanes, blocks, the
//! order of every sum and the tree are those of the standard plans: with 64
//! lanes per row a wave holds the sums of lane `l` and of lane `l + 32` apart
//! and adds them first, which is the first step of the tree.
//!
//! The variant is written as a tile of `2 G` rows with shuffles and the
//! bitfield decoder; no other variant combines the two.
use super::{
    DECODE_FUNCTIONS, DenseVariant, PROD_BUFFERS, PROD_EPILOGUE, ProdKey, RT_WORDS, Result,
    decoder, def, epilogue_defs, header, mathfn,
};
use crate::Error;

/// Whether a variant is a wave tile.
pub(crate) fn is_wave(v: DenseVariant) -> bool {
    matches!(
        v,
        DenseVariant::Tile {
            shuffle: true,
            bfe: true,
            ..
        }
    )
}

/// The kernel of `p`; `lanes` per matrix row (64, or 32 for the narrow plan).
pub(crate) fn source(p: &ProdKey, id: &str, lanes: u32) -> Result<String> {
    let rows = p.variant.rows_per_group(p.rows);
    if !matches!(rows, 4 | 8) || !matches!(lanes, 32 | 64) {
        return Err(Error::Plan(format!(
            "wave product: {rows} matrix rows per workgroup, {lanes} lanes per row"
        )));
    }
    if !matches!(p.format.code, crate::kernelgen::Code::Int(_)) {
        return Err(Error::Plan("wave product: integer codes only".into()));
    }
    let mut s = header(64, p.strict, id).replacen(
        "#version 450\n",
        "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require\n",
        1,
    );
    def(&mut s, "R", p.rows);
    def(&mut s, "PART", p.rows.min(4));
    def(&mut s, "G", rows / 2);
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
    s.push_str(crate::variant3::dense::BFE_DECODER);
    s.push_str(&mathfn::glsl());
    s.push_str(BODY);
    s.push_str(PROD_EPILOGUE);
    s.push_str("}\n");
    Ok(s)
}

const BODY: &str = r#"
void main() {
    uint q = gl_SubgroupID * gl_SubgroupSize + gl_SubgroupInvocationID;
    uint lane = q & 31u;
    uint r0 = ((FIRST + gl_WorkGroupID.y) * 2u + (q >> 5u)) * G;
    uint nrows = pc.p[1];
    uint m = max(LIVE, 1u);
    uint row = r0 + lane;
    PREC float acc[R];
    for (uint h = 0u; h < R; h += PART) {
        PREC float low[G * PART];
        PREC float high[G * PART];
        for (uint e = 0u; e < G * PART; e++) { low[e] = 0.0; high[e] = 0.0; }
        for (uint s = 0u; s < NBLK; s += 32u) {
            uint k = s + lane;
            if (k < NBLK) {
                vec4 xr[PART * 8];
                for (uint n = 0u; n < PART; n++) {
                    uint xb = ((pc.p[4] + min(h + n, m - 1u) * pc.p[5]) >> 2u) + k * 8u;
                    for (uint j = 0u; j < 8u; j++) xr[n * 8u + j] = XV.x[xb + j];
                }
                for (uint g = 0u; g < G; g++) {
                    // Rows past the end of the matrix recompute its last row;
                    // their results are never stored.
                    uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
                    for (uint i = 0u; i < BITS; i++) blk[i] = W.w[cb + k * BITS + i];
                    PREC vec4 t[PART];
                    for (uint n = 0u; n < PART; n++) t[n] = vec4(0.0);
                    for (uint j = 0u; j < 8u; j++) {
                        vec4 v = DEC4(0u, j);
                        for (uint n = 0u; n < PART; n++) {
                            PREC vec4 prod = v * xr[n * 8u + j];
                            t[n] += prod;
                        }
                    }
                    float sc = BLOCK_SCALE(cb + CODE_WORDS, k);
                    for (uint n = 0u; n < PART; n++) {
                        PREC float s01 = t[n].x + t[n].y;
                        PREC float s23 = t[n].z + t[n].w;
                        PREC float blocksum = s01 + s23;
                        PREC float scaled = sc * blocksum;
                        if (LPR == 64u && (s & 32u) != 0u) high[g * PART + n] += scaled;
                        else low[g * PART + n] += scaled;
                    }
                }
            }
        }
        for (uint e = 0u; e < G * PART; e++) {
            PREC float v = low[e];
            if (LPR == 64u) v += high[e];
            // Every lane of the half ends with the same sum: additions of the
            // same pairs.
            for (uint st = 16u; st > 0u; st >>= 1u) {
                PREC float o = subgroupShuffleXor(v, st);
                v += o;
            }
            if (lane == e / PART) acc[h + e % PART] = v;
        }
    }
    if (lane >= G || row >= nrows) return;
"#;

#[cfg(test)]
mod tests {
    use super::super::{Epilogue, TrunkKey};
    use super::*;
    use crate::kernelgen::{RowPlan, WeightFormat};

    #[test]
    fn waves_translate_and_declare_their_needs() -> Result<()> {
        let mut kernels = crate::kernels::for_test("waves_translate_and_declare_their_needs");
        for (bits, cols, epilogue) in [
            (5, 768, Epilogue::Store),
            (
                5,
                3072,
                Epilogue::Act {
                    clamp_bits: 16f32.to_bits(),
                },
            ),
            (5, 4096, Epilogue::Store),
            (
                6,
                4096,
                Epilogue::Write {
                    streams: 3,
                    d: 3072,
                    store_update: false,
                },
            ),
        ] {
            for (_, variant) in DenseVariant::waves() {
                for rows in [1, 2, 3, 4, 8] {
                    let k = TrunkKey::Prod(ProdKey {
                        format: WeightFormat::int_e4m4(bits),
                        cols,
                        rows,
                        plan: RowPlan::WIDE,
                        strict: true,
                        epilogue,
                        variant,
                    });
                    let glsl = k.glsl()?;
                    let found = crate::requires::scan_glsl(&glsl);
                    assert!(found.within(variant.requires()), "{found:?}");
                    if rows <= 3 {
                        if let Some(kernels) = &mut kernels {
                            kernels.compiler.spirv(&glsl)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// No other variant is taken for a wave.
    #[test]
    fn the_names_are_apart() {
        assert!(DenseVariant::catalogue().iter().all(|(_, v)| !is_wave(*v)));
        assert!(DenseVariant::waves().iter().all(|(_, v)| is_wave(*v)));
    }
}
