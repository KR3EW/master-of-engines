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
//! [`Load`]: a wave asks for the codes of a matrix row, waits, multiplies, and only then asks
//! for the next row. It can ask for all `G` rows at once instead. The same words go through the
//! same operations in the same order, so the bits stay.
use super::{
    DECODE_FUNCTIONS, DenseVariant, PROD_BUFFERS, PROD_EPILOGUE, ProdKey, RT_WORDS, Result,
    decoder, def, epilogue_defs, header, mathfn,
};
use crate::Error;
use crate::kernelgen::{Code, WeightFormat};

/// When a wave of a tile loads what belongs to its matrix rows (`wave_load` in a kernel tuning).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum Load {
    /// Row by row.
    #[default]
    Std,
    /// The codes of all rows before the first product.
    Codes,
    /// The codes and the scales of all rows before the first product.
    CodesScale,
}

impl Load {
    /// The names in a tuning, the standard first.
    pub const NAMES: [&str; 3] = ["std", "codes", "codes-scale"];

    /// From a name of [`Load::NAMES`].
    pub fn from_name(name: &str) -> Load {
        match name {
            "codes" => Load::Codes,
            "codes-scale" => Load::CodesScale,
            _ => Load::Std,
        }
    }

    /// Its name in a tuning.
    pub fn name(self) -> &'static str {
        Load::NAMES[self as usize]
    }

    /// What it adds to the name of a kernel.
    fn suffix(self) -> &'static str {
        match self {
            Load::Std => "",
            Load::Codes => "/ahead",
            Load::CodesScale => "/ahead-scale",
        }
    }
}

/// Most rows of a pass whose wave tiles load ahead; the kernels for more hold twice the sums.
const AHEAD_ROWS: u32 = 4;

/// Name and source of the wave tile `p` that loads ahead, if `load` asks for one. `id`: the name
/// of the kernel it stands for. `None` keeps that kernel.
pub(crate) fn ahead(
    p: &ProdKey,
    id: &str,
    lanes: u32,
    load: Load,
) -> Result<Option<(String, String)>> {
    let takes = is_wave(p.variant)
        && p.strict
        && matches!(p.format.code, Code::Int(_))
        && p.rows <= AHEAD_ROWS;
    if load == Load::Std || !takes {
        return Ok(None);
    }
    let id = format!("{id}{}", load.suffix());
    let source = text(p, &id, lanes, load)?;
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
    text(p, id, lanes, Load::Std)
}

fn text(p: &ProdKey, id: &str, lanes: u32, load: Load) -> Result<String> {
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
    def(
        &mut s,
        "AHEAD",
        if load == Load::Std { 1 } else { rows / 2 },
    );
    def(&mut s, "RT_WORDS", RT_WORDS);
    epilogue_defs(&mut s, p.epilogue)?;
    s.push_str(PROD_BUFFERS);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(&decoder(p.format));
    if matches!(p.format.code, Code::Int(_)) {
        s.push_str(crate::variant3::dense::BFE_DECODER);
    }
    s.push_str(&mathfn::glsl());
    s.push_str(&body(load)?);
    s.push_str(PROD_EPILOGUE);
    s.push_str("}\n");
    Ok(s)
}

/// The body with its loads where `load` wants them.
fn body(load: Load) -> Result<String> {
    if load == Load::Std {
        return Ok(BODY.to_owned());
    }
    let scales = load == Load::CodesScale;
    let only = |on: bool, line: &'static str| if on { line } else { "" };
    let rows = format!(
        "{}                for (uint g = 0u; g < G; g++) {{
                    // Rows past the end of the matrix recompute its last row;
                    // their results are never stored.
                    uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
                    for (uint i = 0u; i < BITS; i++) blk[g * BITS + i] = W.w[cb + k * BITS + i];
{}                }}
                for (uint g = 0u; g < G; g++) {{
{}",
        only(scales, "                float scales[G];\n"),
        only(
            scales,
            "                    scales[g] = BLOCK_SCALE(cb + CODE_WORDS, k);\n"
        ),
        only(
            !scales,
            "                    uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;\n"
        ),
    );
    let mut changes = vec![("DEC4(0u, j)", "DEC4(g * BITS, j)")];
    if scales {
        changes.push(("BLOCK_SCALE(cb + CODE_WORDS, k)", "scales[g]"));
    }
    changes.push((ROW, &rows));
    let mut s = BODY.to_owned();
    for (from, to) in changes {
        if s.matches(from).count() != 1 {
            return Err(Error::Plan("wave product: the text changed".into()));
        }
        s = s.replacen(from, to, 1);
    }
    Ok(s)
}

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
    /// order, and no code is asked for after the first product.
    #[test]
    fn loading_ahead_keeps_the_arithmetic() -> Result<()> {
        let mut kernels = crate::kernels::for_test("loading_ahead_keeps_the_arithmetic");
        for (_, variant) in DenseVariant::waves() {
            for rows in [1, 2, 3, 4, 8] {
                for (bits, lanes) in [(5, 64), (6, 32), (8, 64)] {
                    let p = ProdKey {
                        format: WeightFormat::int_e4m4(bits),
                        cols: 1536,
                        rows,
                        plan: RowPlan::WIDE,
                        strict: true,
                        epilogue: Epilogue::Store,
                        variant,
                    };
                    assert_eq!(ahead(&p, "x", lanes, Load::Std)?, None);
                    let plain = source(&p, "x", lanes)?;
                    let sums = |s: &str| -> Vec<String> {
                        let from = s.find("void main").unwrap();
                        let line = |l: &&str| l.contains("PREC") || l.contains("+=");
                        s[from..].lines().filter(line).map(str::to_owned).collect()
                    };
                    for load in [Load::Codes, Load::CodesScale] {
                        let made = ahead(&p, "x", lanes, load)?;
                        assert_eq!(made.is_some(), rows <= 4, "{rows} rows");
                        let Some((id, glsl)) = made else { continue };
                        assert_eq!(id, format!("x{}", load.suffix()));
                        assert_eq!(sums(&glsl), sums(&plain));
                        let at = |what: &str| glsl.rfind(what).unwrap();
                        let first = glsl.find("PREC vec4 prod").unwrap();
                        assert!(at("] = W.w[cb") < first);
                        assert_eq!(at("BLOCK_SCALE(cb") < first, load == Load::CodesScale);
                        assert!(glsl.contains(&format!("#define AHEAD {}", variant_rows(&p))));
                        let found = crate::requires::scan_glsl(&glsl);
                        assert!(found.within(variant.requires()), "{found:?}");
                        // One rounding per weight finds every product here too.
                        let id = format!("trunk-prod/{id}");
                        let named = text(&p, &id, lanes, load)?;
                        assert!(crate::fuse::fused(&named)?.is_some());
                        if let Some(kernels) = &mut kernels {
                            kernels.compiler.spirv(&glsl)?;
                        }
                    }
                }
            }
        }
        // FP8 and kernels that are no waves stay as they are.
        let (_, wave) = DenseVariant::waves()[0];
        let mut p = ProdKey {
            format: WeightFormat::FP8,
            cols: 3072,
            rows: 2,
            plan: RowPlan::WIDE,
            strict: true,
            epilogue: Epilogue::Store,
            variant: wave,
        };
        assert_eq!(ahead(&p, "x", 64, Load::Codes)?, None);
        p.format = WeightFormat::int_e4m4(5);
        p.variant = DenseVariant::Std;
        assert_eq!(ahead(&p, "x", 64, Load::Codes)?, None);
        for name in Load::NAMES {
            assert_eq!(Load::from_name(name).name(), name);
        }
        Ok(())
    }

    /// Matrix rows per wave.
    fn variant_rows(p: &ProdKey) -> u32 {
        p.variant.rows_per_group(p.rows) / 2
    }

    /// No other variant is taken for a wave.
    #[test]
    fn the_names_are_apart() {
        assert!(DenseVariant::catalogue().iter().all(|(_, v)| !is_wave(*v)));
        assert!(DenseVariant::waves().iter().all(|(_, v)| is_wave(*v)));
    }
}
