//! Optional panel schedule for dense output projections.
use super::*;

pub(super) fn key(label: &str, m: u32, k: u32) -> String {
    let stem = label_stem(label);
    match (stem.as_str(), m, k) {
        ("output", 3072, 1536) => "output-gdp".into(),
        ("output", 3072, 4096) => "output-attn".into(),
        _ => stem,
    }
}

/// Experimental larger panel, with the same K traversal and prefetch.
pub const WIDE: F16Variant = F16Variant {
    name: "pf16-dense-t256x128-sg8-whx",
    frag_m: 8,
    ..DENSE_WHX128
};

// Keep complete residual fragments in registers. Use the same scalar
// operations on each component, including the two separate roundings.
const WRITE: &str = r#"
#if EPI == 3 || EPI == 4
            if (tok + 16u <= nrows && row + 16u <= mrows) {
                uint t = n0 + tok;
                uint col = pc.p[8] + row;
#if EPI == 4
                CM_C addend;
                coopMatLoad(addend, Y.f, pc.p[12] + t * pc.p[13] + col, pc.p[13], gl_CooperativeMatrixLayoutRowMajor);
                for (int q=0; q<c.length(); q++) {
                    PREC float sum = c[q] + addend[q];
                    c[q] = sum;
                }
#endif
                for (uint s=0u; s<NSTREAMS; ++s) {
                    uint off = pc.p[10] + t * pc.p[11] + s * DMODEL + col;
                    CM_C prev;
                    coopMatLoad(prev, Y.f, off, pc.p[11], gl_CooperativeMatrixLayoutRowMajor);
                    for (int q=0; q<c.length(); q++) {
                        PREC float a = PF(pc.p[9]+s) * prev[q];
                        PREC float b = PF(pc.p[9]+NSTREAMS+s) * c[q];
                        PREC float val = a + b;
                        prev[q] = val;
                    }
                    coopMatStore(prev, Y.f, off, pc.p[11], gl_CooperativeMatrixLayoutRowMajor);
                }
#if STORE_UPDATE == 1
                coopMatStore(c, Y.f, pc.p[6] + t * pc.p[7] + col, pc.p[7], gl_CooperativeMatrixLayoutRowMajor);
#endif
            } else
#endif
"#;

/// Generate the full-fragment tail, retaining the ordinary partial tail.
pub fn source(
    v: &F16Variant,
    fmt: WeightFormat,
    k: u32,
    epi: &PfEpilogue,
) -> Result<(String, String)> {
    let (id, g) = dense_glsl(v, fmt, k, epi)?;
    let (id, g) = if v == &PANEL {
        let g = replace_once(
            &g,
            "(r0 + r) * COLS + (s) * KD + q * 8u",
            "(s) * mrows * KD + (r0 + r) * KD + q * 8u",
            "read strip",
        )?;
        (format!("{id}/strip64"), g)
    } else {
        (id, g)
    };
    if matches!(epi, PfEpilogue::Store | PfEpilogue::StoreHalf { .. }) {
        return Ok((id, g));
    }
    if matches!(epi, PfEpilogue::Act { .. }) {
        // FP16 pairs occupy the first half of the private hidden region.
        // The row stride passed to the producer is in packed words.
        let g = replace_once(
            &g,
            "layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } Y;",
            "layout(std430, set = 0, binding = 3) buffer B3 { uint bits[]; } Packed;",
            "packed output",
        )?;
        // Materialize the F32 activation before conversion. Keeping the
        // multiply and half cast in one expression can change midpoint bits.
        let marker = "if (tok < nrows && row < mrows) {\n                coopMatStore(c, scr_s";
        let g = replace_once(
            &g,
            marker,
            "if (tok < nrows && row < mrows) {\n                for (int q=0; q<c.length(); q++) c[q]=det_act(c[q]);\n                coopMatStore(c, scr_s",
            "F32 activation",
        )?;
        let g = replace_once(
            &g,
            "Y.f[pc.p[6] + xrow_ * pc.p[7] + gr] = det_act(v);",
            r#"if ((gr & 1u) == 0u && grow + 1u < mrows) {
                            f16vec2 pair = f16vec2(v, scr_s[slot + e_ + 1u]);
                            Packed.bits[pc.p[6] + xrow_ * pc.p[7] + gr/2u] = packFloat2x16(pair);
                        }"#,
            "packed activation",
        )?;
        return Ok((format!("{id}/packed-act"), g));
    }
    let mark = "#if EPI == 0 && DIRECT_STORE == 1";
    Ok((
        format!("{id}/panel"),
        replace_once(&g, mark, &format!("{WRITE}{mark}"), "panel tail")?,
    ))
}

/// Convert just the live rows and actual columns. Keep the existing stride
/// in both buffers, even when another product uses a wider hidden vector.
pub fn live_x() -> Result<(String, String)> {
    let (_, g) = cvtx_glsl()?;
    let g = replace_once(
        &g,
        "if (i >= pc.p[1]) return;",
        r#"if (i >= pc.p[1]) return;
    uint row = i / pc.p[7];
    if (row >= CTL.c[pc.p[0] * 8u + 5u]) return;
    i += row * (pc.p[5] - pc.p[7]);"#,
        "live rows",
    )?;
    Ok(("pf16/cvt-x-live".into(), g))
}
pub(super) fn select(mode: Option<&str>, label: &str, m: u32, k: u32) -> Option<F16Variant> {
    let name = key(label, m, k);
    if m != 3072
        || !matches!(
            (name.as_str(), k),
            ("output-gdp", 1536)
                | ("output-attn", 4096)
                | ("up", 768)
                | ("shared w2", 4096)
                | ("w2", 12288)
        )
    {
        return None;
    }
    match mode {
        Some("panel") => Some(PANEL),
        Some("128") => Some(DENSE_WHX128),
        Some("mixed") if name == "output-gdp" => Some(DENSE_WHX128),
        Some("mixed") => Some(PANEL),
        _ => None,
    }
}

/// Only the private hidden vector between paired products changes layout.
/// Reject unsupported shapes rather than changing just one side of a pair.
pub(crate) fn pair(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    spec: &ProdSpec,
    pieces: &mut Vec<Piece>,
    resident_weight: bool,
) -> Result<()> {
    let name = label_stem(&spec.label);
    let (width, first) = match name.as_str() {
        "shared w1" => (4096, true),
        "shared w2" => (4096, false),
        "w1" => (12288, true),
        "w2" => (12288, false),
        _ => return Ok(()),
    };
    let m = spec.matrix;
    let err = || Error::Plan("packed activation requires a staged pair of matching widths".into());
    if pieces.len() < 3 - usize::from(resident_weight)
        || !matches!(&pieces[pieces.len()-2].stage,Stage::Work(w) if w.label.ends_with(" f16 convert x"))
    {
        return Err(err());
    }
    let Some(Piece {
        stage: Stage::Work(w),
        ..
    }) = pieces.last_mut()
    else {
        return Err(err());
    };
    if first {
        if m.rows != width
            || m.cols != 3072
            || spec.y_stride < width
            || !spec.y_base.is_multiple_of(4)
            || !matches!(spec.epilogue, PfEpilogue::Act { .. })
        {
            return Err(err());
        }
        let v = if m.rows >= dense128_from() {
            DENSE_WHX128
        } else {
            DENSE_WHX
        };
        let (format, cols, epilogue) = (m.format, m.cols, &spec.epilogue);
        let parts = format_args!("panel {resident_weight} {v:?} {format:?} {cols} {epilogue:?}");
        w.pipeline = made(gpu, kernels, parts, v.subgroup, || {
            let source = source(&v, format, cols, epilogue)?;
            if resident_weight {
                resident::strip_source(source)
            } else {
                Ok(source)
            }
        })?;
        w.pc[7] = width / 2;
    } else {
        if m.cols != width
            || m.rows != 3072
            || spec.x_stride < width
            || !spec.x_base.is_multiple_of(4)
        {
            return Err(err());
        }
        w.buffers[1] = spec.x;
        w.pc[4] = spec.x_base.checked_mul(2).ok_or_else(err)?;
        w.pc[5] = width;
        pieces.remove(pieces.len() - 2);
    }
    Ok(())
}
/// A complete K strip across all output rows, ready for the next prefetch.
pub const PANEL: F16Variant = F16Variant {
    name: "pf16-panel-k64",
    ..DENSE_WHX128
};
/// Scatter straight from each arena segment into the shared strip layout.
/// p6 is the offset of this segment in halves, p7 the full matrix height.
pub fn weight(f: WeightFormat, k: u32) -> Result<(String, String)> {
    if !k.is_multiple_of(64) || k == 0 {
        return Err(Error::Plan(
            "panel width must be a positive multiple of 64".into(),
        ));
    }
    let (id, g) = cvt_glsl(f, k)?;
    let g = replace_once(
        &g,
        "(pc.p[6] >> 3u) + (r * COLS + kb * 32u) / 8u",
        "((pc.p[6] / COLS + r) * 64u + (kb / 2u) * pc.p[7] * 64u + (kb % 2u) * 32u) / 8u",
        "weight strips",
    )?;
    Ok((format!("{id}/strip64"), g))
}

/// [`weight`] into blocks of 16 rows and 16 columns, 512 bytes each, all blocks of 16 rows in a
/// line: the order in which a matrix register takes them.
pub fn weight_blocks(f: WeightFormat, k: u32) -> Result<(String, String)> {
    let (id, g) = weight(f, k)?;
    let g = replace_once(
        &g,
        "((pc.p[6] / COLS + r) * 64u + (kb / 2u) * pc.p[7] * 64u + (kb % 2u) * 32u) / 8u",
        "(((pc.p[6] / COLS + r) / 16u) * (COLS / 16u) + kb * 2u) * 32u + ((pc.p[6] / COLS + r) % 16u) * 2u",
        "weight blocks",
    )?;
    let g = replace_once(
        &g,
        "YV.o[ob + j / 2u]",
        "YV.o[ob + (j / 2u) % 2u + (j / 4u) * 32u]",
        "weight blocks",
    )?;
    Ok((id.replace("/strip64", "/blocks16"), g))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn k_major_roundtrip() {
        let (_, cv) = weight(WeightFormat::BF16, 1536).unwrap();
        let (_, mm) = source(&PANEL, WeightFormat::BF16, 1536, &PfEpilogue::Store).unwrap();
        assert!(cv.contains("pc.p[7] * 64u"));
        assert!(mm.contains("mrows * KD"));
        for m in [192u32, 3072] {
            for r in 0..m {
                for kb in 0..48u32 {
                    let start = (r / 71) * 71;
                    let packed = ((start * 1536) / 1536 + r - start) * 64
                        + (kb / 2) * m * 64
                        + (kb % 2) * 32;
                    assert_eq!(packed, (kb / 2 * m + r) * 64 + (kb % 2) * 32);
                    assert!(packed + 32 <= m * 1536);
                }
            }
        }
        let Some(kernels) = crate::kernels::for_test("k_major_roundtrip") else {
            return;
        };
        for shader in [cv, mm] {
            spirv(&kernels, &shader).unwrap();
        }
    }
    #[test]
    fn act_pair_is_packed() {
        let epi = PfEpilogue::Act {
            clamp_bits: 16.0f32.to_bits(),
        };
        let (_, g) = source(&DENSE_WHX128, WeightFormat::FP8, 3072, &epi).unwrap();
        assert!(g.contains("packFloat2x16(pair)"));
        if let Some(kernels) = crate::kernels::for_test("act_pair_is_packed") {
            spirv(&kernels, &g).unwrap();
        }
    }
    #[test]
    fn split_outputs() {
        assert_eq!(key("layers.1 output", 3072, 1536), "output-gdp");
        assert_eq!(key("layers.2 output", 3072, 4096), "output-attn");
        assert_eq!(key("layers.2 output", 128, 64), "output");
    }
    #[test]
    fn full_and_partial_fragments() {
        let mut sources = Vec::new();
        for (k, epi) in [
            (
                1536,
                PfEpilogue::Write {
                    streams: 3,
                    d: 3072,
                    store_update: true,
                },
            ),
            (
                768,
                PfEpilogue::WriteAdd {
                    streams: 3,
                    d: 3072,
                    store_update: true,
                },
            ),
        ] {
            for v in [DENSE_WHX128, WIDE] {
                let (_, g) = source(&v, WeightFormat::BF16, k, &epi).unwrap();
                assert!(g.contains("coopMatLoad(prev"));
                assert!(g.contains("scr_s[slot + e_]"));
                sources.push(g);
            }
        }
        sources.push(live_x().unwrap().1);
        let Some(kernels) = crate::kernels::for_test("full_and_partial_fragments") else {
            return;
        };
        for g in sources {
            spirv(&kernels, &g).unwrap();
        }
    }
}
