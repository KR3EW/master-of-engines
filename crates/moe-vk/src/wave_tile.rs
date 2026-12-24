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
//!
//! [`ahead`]: a wave asks for the codes of a matrix row, waits, multiplies, and only then asks
//! for the next row. It can ask for all `G` rows at once instead. The same words go through the
//! same operations in the same order, so the bits stay.
use super::{
    DECODE_FUNCTIONS, DenseVariant, PROD_BUFFERS, PROD_EPILOGUE, ProdKey, RT_WORDS, Result,
    decoder, def, epilogue_defs, header, mathfn,
};
use crate::Error;
use crate::kernelgen::{Code, WeightFormat};

/// Name and source of the kernel that takes the place of the wave tile `p` and loads the codes
/// and scales of all its matrix rows before the first product (`wave_load` in a kernel tuning).
/// `id`: the name of the kernel it stands for. `None` keeps that kernel.
///
/// Only the products whose machine code gets earlier loads from it with as many waves as before:
/// passes of three rows, 5 and 6 bits, 3072 and more columns. In the others the compiler of the
/// driver loads ahead by itself, or the kernel would need more registers.
pub(crate) fn ahead(p: &ProdKey, id: &str) -> Result<Option<(String, String)>> {
    let gains = is_wave(p.variant)
        && p.strict
        && matches!(p.format.code, Code::Int(5 | 6))
        && p.rows == 3
        && p.variant.rows_per_group(p.rows) == 4
        && p.cols >= 3072;
    if !gains {
        return Ok(None);
    }
    let id = format!("{id}/ahead");
    let source = text(p, &id, 64, true)?;
    Ok(Some((id, source)))
}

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

/// The formats a wave reads: integer codes and FP8 on the block scales of the vendor.
pub(crate) fn reads(format: WeightFormat) -> bool {
    matches!(format.code, Code::Int(_)) || format == WeightFormat::FP8
}

/// The kernel of `p`; `lanes` per matrix row (64, or 32 for the narrow plan).
pub(crate) fn source(p: &ProdKey, id: &str, lanes: u32) -> Result<String> {
    text(p, id, lanes, false)
}

fn text(p: &ProdKey, id: &str, lanes: u32, ahead: bool) -> Result<String> {
    let rows = p.variant.rows_per_group(p.rows);
    if !matches!(rows, 4 | 8) || !matches!(lanes, 32 | 64) {
        return Err(Error::Plan(format!(
            "wave product: {rows} matrix rows per workgroup, {lanes} lanes per row"
        )));
    }
    if !reads(p.format) {
        return Err(Error::Plan("wave product: integer or FP8 codes".into()));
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
    def(&mut s, "AHEAD", if ahead { rows / 2 } else { 1 });
    def(&mut s, "RT_WORDS", RT_WORDS);
    epilogue_defs(&mut s, p.epilogue)?;
    s.push_str(PROD_BUFFERS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(p.format));
    if matches!(p.format.code, Code::Int(_)) {
        s.push_str(crate::variant3::dense::BFE_DECODER);
    }
    s.push_str(&mathfn::glsl());
    if ahead {
        s.push_str(&body_ahead()?);
    } else {
        s.push_str(BODY);
    }
    s.push_str(PROD_EPILOGUE);
    s.push_str("}\n");
    Ok(s)
}

/// The body with all loads of a block of columns before its first product.
fn body_ahead() -> Result<String> {
    let mut s = BODY.to_owned();
    for (from, to) in [
        ("DEC4(0u, j)", "DEC4(g * BITS, j)"),
        ("BLOCK_SCALE(cb + CODE_WORDS, k)", "scales[g]"),
        (ROW, ROWS_AHEAD),
    ] {
        if s.matches(from).count() != 1 {
            return Err(Error::Plan("wave product: the text changed".into()));
        }
        s = s.replacen(from, to, 1);
    }
    Ok(s)
}

const ROWS_AHEAD: &str = "                float scales[G];
                for (uint g = 0u; g < G; g++) {
                    // Rows past the end of the matrix recompute its last row;
                    // their results are never stored.
                    uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
                    for (uint i = 0u; i < BITS; i++) blk[g * BITS + i] = W.w[cb + k * BITS + i];
                    scales[g] = BLOCK_SCALE(cb + CODE_WORDS, k);
                }
                for (uint g = 0u; g < G; g++) {
";
/// Where a wave turns to its next matrix row, and what it loads first.
const ROW: &str = "                for (uint g = 0u; g < G; g++) {
                    // Rows past the end of the matrix recompute its last row;
                    // their results are never stored.
                    uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
                    for (uint i = 0u; i < BITS; i++) blk[i] = W.w[cb + k * BITS + i];
";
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
    use crate::kernelgen::RowPlan;

    #[test]
    fn waves_translate_and_declare_their_needs() -> Result<()> {
        let mut kernels = crate::kernels::for_test("waves_translate_and_declare_their_needs");
        let int = WeightFormat::int_e4m4;
        for (format, cols, epilogue) in [
            (int(5), 768, Epilogue::Store),
            (
                int(5),
                3072,
                Epilogue::Act {
                    clamp_bits: 16f32.to_bits(),
                },
            ),
            (int(5), 4096, Epilogue::Store),
            (WeightFormat::FP8, 3072, Epilogue::Store),
            (WeightFormat::FP8, 12288, Epilogue::Store),
            (
                int(6),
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
                        format,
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
                    if let Some(kernels) = &mut kernels {
                        kernels.compiler.spirv(&glsl)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// FP8 codes run in single precision like the integer ones: no half floats, no matrix
    /// instruction. A device with fewer than 32 lanes is refused by name.
    #[test]
    fn waves_of_fp8_state_what_they_need() -> Result<()> {
        for (_, variant) in DenseVariant::waves() {
            let p = ProdKey {
                format: WeightFormat::FP8,
                cols: 3072,
                rows: 4,
                plan: RowPlan::WIDE,
                strict: true,
                epilogue: Epilogue::Store,
                variant,
            };
            let glsl = TrunkKey::Prod(p).glsl()?;
            for no in ["float16_t", "coopmat", "ibfe_at"] {
                assert!(!glsl.contains(no), "{no}");
            }
            let choice = crate::kernel_choice::product_variant;
            assert_eq!(choice(variant, WeightFormat::FP8, RowPlan::WIDE), variant);
            assert_eq!(
                choice(variant, WeightFormat::BF16, RowPlan::WIDE),
                DenseVariant::Std
            );
            assert!(
                source(
                    &ProdKey {
                        format: WeightFormat::BF16,
                        ..p
                    },
                    "x",
                    64
                )
                .is_err()
            );
            let few = crate::requires::Limits::with_subgroup(8);
            let lacks = variant.requires().unmet(&few).expect("8 lanes");
            assert!(lacks.to_string().contains("at least 32 lanes"));
        }
        Ok(())
    }

    /// Loading ahead moves loads and nothing else: the arithmetic is the same text in the same
    /// order, and nothing is asked for after the first product. It is there for the products that
    /// gain from it and for no other.
    #[test]
    fn loading_ahead_keeps_the_arithmetic() -> Result<()> {
        let mut kernels = crate::kernels::for_test("loading_ahead_keeps_the_arithmetic");
        let sums = |s: &str| -> Vec<String> {
            let from = s.find("void main").unwrap();
            let line = |l: &&str| l.contains("PREC") || l.contains("+=");
            s[from..].lines().filter(line).map(str::to_owned).collect()
        };
        let int = WeightFormat::int_e4m4;
        let mut made = Vec::new();
        for (_, variant) in DenseVariant::waves()
            .into_iter()
            .chain([("std", DenseVariant::Std)])
        {
            for rows in [1, 2, 3, 4, 8] {
                for (format, cols) in [
                    (int(5), 768),
                    (int(5), 3072),
                    (int(6), 4096),
                    (int(8), 3072),
                    (WeightFormat::FP8, 3072),
                ] {
                    let p = ProdKey {
                        format,
                        cols,
                        rows,
                        plan: RowPlan::WIDE,
                        strict: true,
                        epilogue: Epilogue::Store,
                        variant,
                    };
                    let Some((id, glsl)) = ahead(&p, "x")? else {
                        continue;
                    };
                    made.push((rows, format, cols));
                    assert_eq!(id, "x/ahead");
                    assert_eq!(sums(&glsl), sums(&source(&p, "x", 64)?));
                    let first = glsl.find("PREC vec4 prod").unwrap();
                    for load in ["] = W.w[cb", "BLOCK_SCALE(cb"] {
                        assert!(glsl.rfind(load).unwrap() < first, "{load}");
                    }
                    let found = crate::requires::scan_glsl(&glsl);
                    assert!(found.within(variant.requires()), "{found:?}");
                    if let Some(kernels) = &mut kernels {
                        kernels.compiler.spirv(&glsl)?;
                    }
                }
            }
        }
        assert_eq!(made, [(3, int(5), 3072), (3, int(6), 4096)]);
        Ok(())
    }

    /// No other variant is taken for a wave.
    #[test]
    fn the_names_are_apart() {
        assert!(DenseVariant::catalogue().iter().all(|(_, v)| !is_wave(*v)));
        assert!(DenseVariant::waves().iter().all(|(_, v)| is_wave(*v)));
    }
}
