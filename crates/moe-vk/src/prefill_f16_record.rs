//! Address-only adapter between device-f16 loads and T64/DG2 write records.
use super::*;
// Single-source integer offsets for the CPU check and GLSL. Word offsets
// exclude the start of the corresponding projection. No padding in this shape.
macro_rules! address {
    ($name:ident,$glsl:ident,($($arg:ident),+),$expr:expr) => {
        #[cfg(test)]
        fn $name($($arg:u32),+) -> u32 { $expr }
        const $glsl: &str=concat!("uint ", stringify!($name),"(",$("uint ",stringify!($arg),",",)+"uint unused_) { return ",stringify!($expr),"; }\n");
    }
}
address!(
    up_code,
    UC,
    (row, k, w),
    row / 64 * 6528 + k / 4 * 1088 + (k % 4 * 64 + row % 64) * 4 + w
);
address!(
    up_scale,
    US,
    (row, k),
    row / 64 * 6528 + k / 4 * 1088 + 1024 + row % 64
);
address!(
    down_code,
    DC,
    (c, j),
    c / 32 * 3264 + 192 + c % 32 / 2 * 192 + j * 2 + c % 2
);
address!(down_scale, DS, (c, j), c / 32 * 3264 + 2 * j);

/// The sole additional record layout admitted for prefill.
pub fn accepts(shape: &ExpertShape, layout: moe_twin::variant2::Layout) -> bool {
    use moe_twin::variant2::{DownLayout, UpLayout};
    layout.up == UpLayout::T64
        && layout.down == DownLayout::Grouped(2)
        && (shape.latent, shape.hidden, shape.top_k) == (768, 4096, 10)
}
/// Use the same bits and reductions; change only the four address expressions.
pub fn source(v: &F16Variant, shape: &ExpertShape, up: bool) -> Result<(String, String)> {
    if (shape.latent, shape.hidden, shape.top_k) != (768, 4096, 10) {
        return Err(Error::Plan("unsupported T64/DG2 shape".into()));
    }
    let (id, mut src) = expert_glsl(v, shape, up)?;
    let tagged = format!("{id}/t64-dg2");
    src = src.replacen(&id, &tagged, 1);
    let at = src
        .find("void main()")
        .ok_or_else(|| Error::Plan("missing grouped entry".into()))?;
    if up {
        src.insert_str(at, &[UC, US].concat());
    } else {
        src.insert_str(at, &[DC, DS].concat());
    }
    let loads = if up {
        [
            (
                "W.w[cb + kb * BITS + b_]",
                "W.w[wbase + up_code(r0+r,kb,b_,0u)]",
            ),
            (
                "BLOCK_SCALE(cb + CODE_WORDS, kb)",
                "e8m0((W.w[wbase+up_scale(r0+r,kb,0u)] >> ((kb&3u)*8u)) & 255u)",
            ),
        ]
    } else {
        [
            (
                "wbase + W2_CODES + col * COL_WORDS + j",
                "wbase + W2_CODES + down_code(col,j,0u)",
            ),
            (
                "wbase + W2_SCALES + (col / 32u) * SBLK_WORDS + 2u * j",
                "wbase + W2_CODES + down_scale(col,j,0u)",
            ),
        ]
    };
    for (from, to) in loads {
        if src.matches(from).count() != 1 {
            return Err(Error::Plan(format!("expected one grouped load: {from}")));
        }
        src = src.replace(from, to);
    }
    Ok((tagged, src))
}

/// Read the writer's T64/DG2 records with paired prompt products. The
/// cooperative multiply, scale byte selection and reduction order are unchanged.
pub fn pair_source(
    shape: ExpertShape,
    up: bool,
    packed: bool,
    fast: bool,
) -> Result<(String, String)> {
    grouped(pair::source_variant(shape, up, packed, fast)?)
}

pub fn vector_source(shape: ExpertShape, up: bool) -> Result<(String, String)> {
    grouped(pair::vector::source(shape, up)?)
}

/// FP16 values from one packed inner row of a pair to the next with [`spaced`]. Rows of 4096 are
/// 8 KiB apart, so that all rows of a tile fall into the same few places of the cache.
pub const SPACED_ROW: u32 = 4096 + 384;

/// Fewest pairs a buffer has with [`spaced`].
pub const SPACED_PAIRS: u32 = 570;

/// First value of the packed inner rows with [`spaced`] for a buffer of `pairs` rows. The buffer
/// has two values per element and the rows end with it; before them is still the place of the
/// unpacked rows a check asks for (at most 256).
pub fn spaced_base(pairs: u32) -> u32 {
    pairs * (2 * 4096 - SPACED_ROW)
}

/// The kernels of [`vector_source`] with [`SPACED_ROW`] between the packed inner rows: written by
/// the up-projection, read by the down-projection. The same values, elsewhere.
pub fn spaced((id, src): (String, String), up: bool) -> Result<(String, String)> {
    let (from, to) = if up {
        (
            "YU.u[(pc.p[7]*MROWS + dst) >> 1u]",
            format!(
                "YU.u[(pc.p[7]*{}u + (p0 + tok + t)*{SPACED_ROW}u + row + z%16u) >> 1u]",
                spaced_base(1)
            ),
        )
    } else {
        (
            "(p0 + (n)) * COLS + (k0)",
            format!("(p0 + (n)) * {SPACED_ROW}u + (k0)"),
        )
    };
    if src.matches(from).count() != 1 {
        return Err(Error::Plan(format!("expected one inner row: {from}")));
    }
    Ok((format!("{id}/spaced"), src.replacen(from, &to, 1)))
}

fn grouped((id, mut src): (String, String)) -> Result<(String, String)> {
    let at = src
        .find("void main()")
        .ok_or_else(|| Error::Plan("missing paired entry".into()))?;
    src.insert_str(at, &[UC, US, DC, DS].concat());
    // KDW is 32 columns. Each block consumes four code words per row.
    for (from, to, count) in [
        (
            "(wr)+CODE_WORDS+((blk)>>2u)",
            "wbase+up_scale(row_,(blk),0u)",
            2,
        ),
        (
            "wr_ + (((b) * KDW) >> 3u) + CODE_AT(t)",
            "wbase + up_code(row_,(b),CODE_AT(t),0u)",
            1,
        ),
        ("col_ * COL_WORDS + m8_", "down_code(col_,m8_,0u)", 1),
        (
            "W2_SCALES + (((b) * KDW) / 32u + q) * SBLK_WORDS + 2u * m8_",
            "W2_CODES + down_scale((b)*KDW+q*32u,m8_,0u)",
            1,
        ),
    ] {
        if src.matches(from).count() != count {
            return Err(Error::Plan(format!("unexpected paired load: {from}")));
        }
        src = src.replace(from, to);
    }
    Ok((format!("{id}/t64-dg2"), src))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn pair_pipelines(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: ExpertShape,
    packed: bool,
    fast: bool,
    vector: bool,
    space: bool,
    lean: bool,
    half: bool,
    blocks: bool,
) -> Result<(PipelineId, PipelineId)> {
    if (space || lean || half || blocks) && !vector {
        return Err(Error::Plan(
            "spaced inner rows, the lean schedule, halves and blocks need the pair h128v".into(),
        ));
    }
    if vector {
        pair::vector::check_device(gpu)?;
    } else {
        pair::check_device(gpu, packed)?;
    }
    let mut make = |up| {
        let parts = format_args!(
            "record pair {up} {shape:?} {packed} {fast} {vector} {space} {lean} {half} {blocks}"
        );
        made(gpu, kernels, parts, 32, || {
            if vector {
                let mut code = vector_source(shape, up)?;
                if space {
                    code = spaced(code, up)?;
                }
                if lean {
                    code = pair::shape::shaped(code, up, pair::shape::lean(up))?;
                }
                if half && !up {
                    code = crate::prefill::half::expert_down(code)?;
                }
                if blocks && up {
                    code = pair::blocks::up(code)?;
                }
                Ok(code)
            } else {
                pair_source(shape, up, packed, fast)
            }
        })
    };
    Ok((make(true)?, make(false)?))
}

pub(crate) fn pipelines(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: &ExpertShape,
    v: &F16Variant,
) -> Result<(PipelineId, PipelineId)> {
    ensure_deterministic(gpu, kernels)?;
    let mut build = |up| {
        let parts = format_args!("record {up} {v:?} {shape:?}");
        made(gpu, kernels, parts, v.subgroup, || source(v, shape, up))
    };
    Ok((build(true)?, build(false)?))
}
#[cfg(test)]
mod tests {
    use super::*;
    use moe_twin::variant2::*;
    #[test]
    fn packed_pair_sources() {
        let shape = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        for up in [false, true] {
            let (id, s) = vector_source(shape, up).unwrap();
            assert!(id.starts_with("pf16/pair/h128v/") && id.ends_with("/t64-dg2"));
            assert!(s.contains("up_code(row_") && s.contains("down_code(col_"));
            // Written and read at the same distance, up to the end of the buffer and not beyond.
            let (id, s) = spaced((id, s), up).unwrap();
            assert!(id.ends_with("/spaced") && s.contains("*4480u") | s.contains("* 4480u"));
            for pairs in [SPACED_PAIRS, 10 * 12_800] {
                assert_eq!(spaced_base(pairs) + pairs * SPACED_ROW, pairs * 2 * 4096);
                assert!(256 * 2 * 4096 <= spaced_base(pairs));
                assert!(spaced_base(pairs).is_multiple_of(8) && SPACED_ROW.is_multiple_of(8));
            }
        }
        for (packed, fast) in [(false, false), (true, false), (true, true)] {
            for up in [false, true] {
                let (id, source) = pair_source(shape, up, packed, fast).unwrap();
                assert!(id.ends_with("/t64-dg2"));
                assert!(!source.contains("(wr)+CODE_WORDS"));
                assert!(!source.contains("col_ * COL_WORDS"));
                assert!(source.contains("up_code(row_"));
                assert!(source.contains("down_code(col_"));
            }
        }
    }
    #[test]
    fn full_record_matches_twin() {
        let s = ExpertShape {
            latent: 768,
            hidden: 4096,
            top_k: 10,
        };
        for row in 0..s.hidden {
            for k in 0..s.latent / 32 {
                for w in 0..4 {
                    assert_eq!(up_code(row, k, w), t64_code(s, row, k, w));
                }
                assert_eq!(up_scale(row, k), t64_scale(s, row, k / 4));
            }
        }
        for c in 0..s.hidden {
            for j in 0..s.latent / 8 {
                assert_eq!(
                    down_code(c, j) + s.w2_code_offset(),
                    grouped_code(s, 2, c, j)
                );
                assert_eq!(
                    down_scale(c, j) + s.w2_code_offset(),
                    grouped_scale(s, c / 32, 2 * j)
                );
            }
        }
        for up in [false, true] {
            let (id, g) = source(&EXPERT, &s, up).unwrap();
            assert!(g.contains(&id));
        }
    }
}
