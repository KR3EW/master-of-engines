//! Expert tiles of few rows on the prompt path, with the arithmetic of the write path.
//!
//! A tile of the paired products costs almost the same however few rows it has: every subgroup
//! decodes its weights for the matrix instructions. The kernels here compute tiles of at most
//! `ROWS` rows without those instructions, as a generation pass does: one lane per row of the
//! first matrix, eight outputs per lane of the second, and only columns that are not zero are
//! read. They run over the same tile table and the same packed operands as the pair, whose
//! kernels leave those tiles out (`without_small`).
//!
//! Inputs and values between the products are rounded to binary16 as in the pair. The sums are
//! those of the standard order of the write path in single precision
//! (`moe_twin::variant2::Order2::standard`), so the last bits of a small tile differ from those
//! of the pair, and a row may round differently with the number of rows that share its expert.
use super::*;
use crate::kernelgen::DECODE_FUNCTIONS;
use crate::variant::expert::WORD_DECODER;
use crate::variant::rig::def;

/// Largest number of rows of a small tile.
pub const ROWS: u32 = 8;
/// Lanes of the first product: two blocks of 64 matrix rows, the grid of the pair.
pub const UP_LANES: u32 = 128;
/// Lanes of the second product; three groups per tile, the grid of the pair.
pub const DOWN_LANES: u32 = 32;
/// Row counts with a version of their own: registers for eight rows would cost every tile.
const VERSIONS: [u32; 4] = [1, 2, 4, 8];

/// A kernel of the pair that does nothing for small tiles.
pub fn without_small((id, mut s): (String, String)) -> Result<(String, String)> {
    let old = "    if (nrows == 0u) return;\n";
    if s.matches(old).count() != 1 {
        return Err(Error::Plan(format!("{id}: the entry of the pair changed")));
    }
    s = s.replace(old, &format!("    if (nrows <= {ROWS}u) return;\n"));
    Ok((format!("{id}/over{ROWS}"), s))
}

/// Source of a small-tile kernel for records with 64-row blocks and columns in pairs.
pub fn source(shape: ExpertShape, up: bool) -> Result<(String, String)> {
    if (shape.latent, shape.hidden, shape.top_k) != (768, 4096, 10) {
        return Err(Error::Plan("small expert tiles need 768x4096 k10".into()));
    }
    let id = format!(
        "pf16/small{ROWS}/{}/t64-dg2",
        if up { "up" } else { "down" }
    );
    let mut s = String::from("#version 450\n");
    s.push_str("#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require\n");
    s.push_str(&format!("// generated kernel: {id}\n"));
    for (name, v) in [
        ("LS", if up { UP_LANES } else { DOWN_LANES }),
        ("ROWS", ROWS),
        ("LATENT", shape.latent),
        ("HIDDEN", shape.hidden),
        ("W2_CODES", shape.w2_code_offset()),
        ("COL_WORDS", shape.w2_col_words()),
        ("DECODER", 2),
    ] {
        def(&mut s, name, v);
    }
    s.push_str("#define PREC precise\n");
    s.push_str(HEAD);
    s.push_str(DECODE_FUNCTIONS);
    s.push_str(WORD_DECODER);
    if up {
        let c = moe_twin::expert::EXPERT_CLAMP;
        for (name, v) in [("M_CLAMP", c), ("M_INV_CLAMP", 1.0 / c)] {
            s.push_str(&format!(
                "#define {name} uintBitsToFloat(0x{:08x}u)\n",
                v.to_bits()
            ));
        }
        s.push_str(&crate::mathfn::glsl());
    }
    let (shared, body) = if up { UP } else { DOWN };
    s.push_str(shared);
    for r in VERSIONS {
        s.push_str(&format!("#undef R\n#define R {r}u\n"));
        s.push_str(&body.replace("RUN", &format!("run{r}")));
    }
    s.push_str(ENTRY);
    for r in VERSIONS {
        let test = if r == ROWS {
            String::new()
        } else {
            format!("if (m <= {r}u) ")
        };
        s.push_str(&format!("    {test}{{ run{r}(wbase, p0, m); return; }}\n"));
    }
    s.push_str("}\n");
    Ok((id, s))
}

/// The pair without small tiles, then the kernels for those: up, down, small up, small down.
pub(crate) fn pipelines(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
    vector: bool,
    lean: bool,
    half: bool,
    blocks: bool,
) -> Result<[PipelineId; 4]> {
    if (lean || half || blocks) && !vector {
        return Err(Error::Plan(
            "the lean schedule, halves and blocks need the pair h128v".into(),
        ));
    }
    if vector {
        pair::vector::check_device(gpu)?;
    } else {
        pair::check_device(gpu, true)?;
    }
    let mut out = Vec::new();
    for (small, up) in [(false, true), (false, false), (true, true), (true, false)] {
        let parts =
            format_args!("small tiles {small} {up} {vector} {lean} {half} {blocks} {shape:?}");
        // The small kernels work with any subgroup width; whole ones waste no lanes.
        let wave = if small && up { 64 } else { 32 };
        out.push(made(gpu, kernels, parts, wave, || {
            let code = if small {
                source(shape, up)
            } else if lean {
                let code = record::vector_source(shape, up)?;
                without_small(pair::shape::shaped(code, up, pair::shape::lean(up))?)
            } else if vector {
                without_small(record::vector_source(shape, up)?)
            } else {
                without_small(record::pair_source(shape, up, true, true)?)
            }?;
            match (up, small) {
                (true, false) if blocks => pair::blocks::up(code),
                (true, true) if blocks => pair::blocks::small_up(code),
                (false, false) if half => crate::prefill::half::expert_down(code),
                (false, true) if half => crate::prefill::half::small_down(code),
                _ => Ok(code),
            }
        })?);
    }
    out.try_into()
        .map_err(|_| Error::Plan("small expert tiles: four kernels".into()))
}

const HEAD: &str = r#"
layout(local_size_x = LS) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
layout(std430, set = 0, binding = 0) readonly buffer B0 { uint c[]; } CTL;
#define FIRST CTL.c[pc.p[0] * 8u + 3u]
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 1) readonly buffer B1v2 { uvec2 w[]; } W2;
layout(std430, set = 0, binding = 1) readonly buffer B1v4 { uvec4 w[]; } W4;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uvec2 x[]; } X2;
layout(std430, set = 0, binding = 2) readonly buffer B2v4 { uvec4 x[]; } X4;
layout(std430, set = 0, binding = 3) writeonly buffer B3 { float f[]; } Y;
layout(std430, set = 0, binding = 3) writeonly buffer B3u { uint u[]; } YU;
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
#define HALVES(u) vec2(unpackFloat2x16(u))
"#;

/// A block of 64 matrix rows: per 128 inputs four code words of 32 inputs for every row, then
/// one word with the four scales of every row.
const UP: (&str, &str) = (
    r#"
shared float hs[ROWS * LS];
"#,
    r#"
void RUN(uint wbase, uint p0, uint m) {
    uint lid = gl_LocalInvocationID.x;
    uint lane = lid & 63u;
    uint block = gl_WorkGroupID.x * 2u + (lid >> 6u);
    uint xb[R];
    for (uint n = 0u; n < R; n++) xb[n] = (pc.p[4] + (p0 + min(n, m - 1u)) * LATENT) >> 2u;
    PREC float acc[R];
    for (uint n = 0u; n < R; n++) acc[n] = 0.0;
    for (uint q = 0u; q < LATENT / 128u; q++) {
        uint cb = wbase + block * 6528u + q * 1088u;
        uvec4 c[4];
        for (uint k = 0u; k < 4u; k++) c[k] = W4.w[(cb >> 2u) + k * 64u + lane];
        uint sw = W.w[cb + 1024u + lane];
        for (uint k = 0u; k < 4u; k++) {
            float sc = e8m0((sw >> (8u * k)) & 255u);
            PREC vec4 t[R];
            for (uint n = 0u; n < R; n++) t[n] = vec4(0.0);
            for (uint j = 0u; j < 4u; j++) {
                vec4 v0;
                vec4 v1;
                DEC8(c[k][j], v0, v1);
                uint at = q * 32u + k * 8u + j * 2u;
                for (uint n = 0u; n < R; n++) {
                    uvec2 a = X2.x[xb[n] + at];
                    uvec2 b = X2.x[xb[n] + at + 1u];
                    PREC vec4 pa = v0 * vec4(HALVES(a.x), HALVES(a.y));
                    t[n] += pa;
                    PREC vec4 pb = v1 * vec4(HALVES(b.x), HALVES(b.y));
                    t[n] += pb;
                }
            }
            for (uint n = 0u; n < R; n++) {
                PREC float s01 = t[n].x + t[n].y;
                PREC float s23 = t[n].z + t[n].w;
                PREC float bs = s01 + s23;
                PREC float scaled = sc * bs;
                acc[n] += scaled;
            }
        }
    }
    for (uint n = 0u; n < R; n++) hs[n * LS + lid] = det_act(acc[n]);
    barrier();
    // Two matrix rows share a word.
    uint out_ = (pc.p[7] + p0) * HIDDEN + gl_WorkGroupID.x * LS;
    for (uint i = lid; i < m * (LS / 2u); i += LS) {
        uint n = i / (LS / 2u);
        uint r = 2u * (i % (LS / 2u));
        YU.u[(out_ + n * HIDDEN + r) >> 1u] =
            packFloat2x16(f16vec2(vec2(hs[n * LS + r], hs[n * LS + r + 1u])));
    }
}
"#,
);

/// Eight outputs per lane. Values of 128 columns are staged for the group while it adds the
/// 128 before them.
const DOWN: (&str, &str) = (
    r#"
#define SLAB 128u
shared float hs[2u * ROWS * SLAB];
shared uint on[2u * ROWS * 16u];
void stage(uint sl, uint p0, uint m, uint lid) {
    uint to = (sl & 1u) * ROWS;
    for (uint i = lid; i < m * 16u; i += LS) {
        uint n = i >> 4u;
        uint b = i & 15u;
        uvec4 a = X4.x[(pc.p[4] + (p0 + n) * HIDDEN + sl * SLAB + b * 8u) >> 3u];
        uint at = (to + n) * SLAB + b * 8u;
        uint bits = 0u;
        for (uint k = 0u; k < 4u; k++) {
            vec2 v = HALVES(a[k]);
            hs[at + 2u * k] = v.x;
            hs[at + 2u * k + 1u] = v.y;
            bits |= ((a[k] & 0x7fffu) != 0u ? 1u : 0u) << (2u * k);
            bits |= ((a[k] & 0x7fff0000u) != 0u ? 2u : 0u) << (2u * k);
        }
        on[(to + n) * 16u + b] = bits;
    }
}
"#,
    r#"
void RUN(uint wbase, uint p0, uint m) {
    uint lid = gl_LocalInvocationID.x;
    uint j = gl_WorkGroupID.x * LS + lid;
    PREC vec4 lo[R];
    PREC vec4 hi[R];
    for (uint n = 0u; n < R; n++) { lo[n] = vec4(0.0); hi[n] = vec4(0.0); }
    stage(0u, p0, m, lid);
    barrier();
    for (uint sl = 0u; sl < HIDDEN / SLAB; sl++) {
        if ((sl + 1u) * SLAB < HIDDEN) stage(sl + 1u, p0, m, lid);
        uint from = (sl & 1u) * ROWS;
        for (uint cb = 0u; cb < SLAB / 32u; cb++) {
            uint bits = 0u;
            for (uint n = 0u; n < m; n++) {
                uint at = (from + n) * 16u + cb * 4u;
                bits |= on[at] | on[at + 1u] << 8u | on[at + 2u] << 16u | on[at + 3u] << 24u;
            }
            if (bits == 0u) continue;
            // Scales of the block, then pairs of columns.
            uint bb = wbase + W2_CODES + (sl * (SLAB / 32u) + cb) * 34u * COL_WORDS;
            uvec2 sp = W2.w[(bb >> 1u) + j];
            uvec2 cw[16];
            for (uint g = 0u; g < 16u; g++) {
                bool any_ = ((bits >> (2u * g)) & 3u) != 0u;
                cw[g] = any_ ? W2.w[((bb + 2u * COL_WORDS) >> 1u) + g * COL_WORDS + j] : uvec2(0u);
            }
            vec4 sclo = e8m0_x4(sp.x);
            vec4 schi = e8m0_x4(sp.y);
            while (bits != 0u) {
                uint ci = uint(findLSB(bits));
                bits &= bits - 1u;
                vec4 dlo;
                vec4 dhi;
                DEC8(cw[ci >> 1u][ci & 1u], dlo, dhi);
                PREC vec4 vlo = dlo * sclo;
                PREC vec4 vhi = dhi * schi;
                for (uint n = 0u; n < R; n++) {
                    vec4 h = vec4(hs[(from + min(n, m - 1u)) * SLAB + cb * 32u + ci]);
                    PREC vec4 plo = h * vlo;
                    PREC vec4 phi = h * vhi;
                    lo[n] += plo;
                    hi[n] += phi;
                }
            }
        }
        barrier();
    }
    for (uint n = 0u; n < R; n++) {
        if (n < m) {
            uint zb = pc.p[6] + (p0 + n) * LATENT + 8u * j;
            for (uint k = 0u; k < 4u; k++) {
                Y.f[zb + k] = lo[n][k];
                Y.f[zb + 4u + k] = hi[n][k];
            }
        }
    }
}
"#,
);

/// Tiles the pair would refuse, or computes, are not touched: it reports them.
const ENTRY: &str = r#"
void main() {
    uint tb = pc.p[9] + (FIRST + gl_WorkGroupID.y + pc.p[15]) * 4u;
    uint e = T.t[tb];
    uint p0 = T.t[tb + 1u];
    uint m = T.t[tb + 2u];
    if (m == 0u || m > ROWS || e >= pc.p[8] || p0 > pc.p[7] || m > pc.p[7] - p0) return;
    uint wbase = pc.p[2] + e * pc.p[3];
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use moe_twin::variant2 as v2;

    const SHAPE: ExpertShape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };

    #[test]
    fn the_addresses_are_those_of_the_records() {
        let s = SHAPE;
        for row in (0..s.hidden).step_by(37) {
            for b in 0..24 {
                let cb = row / 64 * 6528 + b / 4 * 1088;
                let code = cb + (b % 4) * 256 + row % 64 * 4;
                assert_eq!(code, v2::t64_code(s, row, b, 0));
                assert_eq!(cb + 1024 + row % 64, v2::t64_scale(s, row, b / 4));
            }
        }
        for c in (0..s.hidden).step_by(13) {
            for j in 0..96 {
                let bb = s.w2_code_offset() + c / 32 * 34 * 96;
                let g = c % 32 / 2;
                assert_eq!(
                    bb + 192 + g * 192 + 2 * j + c % 2,
                    v2::grouped_code(s, 2, c, j)
                );
                assert_eq!(bb + 2 * j, v2::grouped_scale(s, c / 32, 2 * j));
            }
        }
    }

    #[test]
    fn the_pair_only_loses_its_small_tiles() {
        for up in [false, true] {
            for old in [
                record::vector_source(SHAPE, up).unwrap(),
                record::pair_source(SHAPE, up, true, true).unwrap(),
            ] {
                let (id, new) = without_small(old.clone()).unwrap();
                assert_eq!(id, format!("{}/over8", old.0));
                assert_eq!(
                    new.replace("nrows <= 8u) return;", "nrows == 0u) return;"),
                    old.1
                );
            }
        }
    }

    #[test]
    fn the_small_kernels_translate_and_only_write_their_output() {
        let sources = [true, false].map(|up| source(SHAPE, up).unwrap());
        for (id, g) in &sources {
            assert!(g.contains(id) && !g.contains("subgroup"));
            let shared = crate::requires::scan_shared_bytes(g).unwrap();
            assert!(
                shared <= 16 << 10,
                "{id}: {shared} bytes of workgroup memory"
            );
        }
        let Some(mut kernels) = crate::kernels::for_test("small_tiles") else {
            return;
        };
        for (id, g) in &sources {
            let words = kernels.compiler.spirv(g).unwrap();
            let access = crate::hazard::spirv_access(&words);
            // They run beside the pair, which writes the same buffer elsewhere.
            assert!(access[3].write && !access[3].read, "{id}");
            assert!([1, 2, 5].iter().all(|b| !access[*b].write), "{id}");
        }
    }
}
