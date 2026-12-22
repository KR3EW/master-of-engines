//! Tile form of the recurrent mixer's output product: 32 lanes per matrix row.
//!
//! The standard kernel gives each half of a workgroup one matrix row. Here all 32 lanes
//! of a workgroup take `G` rows together: every activation is loaded once per tile, the
//! codes go through the bitfield decoder, and the epilogue runs on `G` lanes side by
//! side. Lane `q` still owns the blocks `q, q + 32`, and the tree over the 32 partial
//! sums is the one of the standard plan, so the bits stay.
use super::{DenseVariant, Epilogue, ProdKey, Result, RowPlan, TrunkKey, WeightFormat};

/// Form key of the output product; the name of a `-bfe` tile variant switches it on.
pub const FORM: &str = "i6-e4m4/c1536/l32/m3072/narrow-write";

/// Return the key used for the grid and the pipeline source, if enabled.
pub fn select(
    p: ProdKey,
    m: u32,
    forms: &[(String, DenseVariant)],
) -> Result<Option<(ProdKey, String, String)>> {
    let plan = RowPlan {
        group_rows: 2,
        grid_width: 8,
        ..RowPlan::WIDE
    };
    if m != 3072
        || p.cols != 1536
        || p.format != WeightFormat::int_e4m4(6)
        || p.plan != plan
        || !p.strict
        || !matches!(
            p.epilogue,
            Epilogue::Write {
                streams: 3,
                d: 3072,
                ..
            }
        )
    {
        return Ok(None);
    }
    let Some((_, variant)) = forms.iter().find(|(form, _)| form == FORM) else {
        return Ok(None);
    };
    if !matches!(
        variant,
        DenseVariant::Tile {
            bfe: true,
            fma: false,
            word: false,
            w32: false,
            ..
        }
    ) {
        return Ok(None);
    }
    // The text of a tile product; only the lanes per row differ from the wide plan.
    let key = ProdKey {
        variant: *variant,
        plan: RowPlan::WIDE,
        ..p
    };
    let id = format!("{}/narrow32", TrunkKey::Prod(key).id());
    if super::wave_tile::is_wave(*variant) {
        let src = super::wave_tile::source(&key, &id, 32)?;
        return Ok(Some((key, id, src)));
    }
    let tail = "    if (q != 0u) return;\n#endif\n    for (uint g = 0u; g < G; g++) {\n        uint row = r0 + g;\n        if (row >= nrows) break;\n        for (uint n = 0u; n < R; n++) acc[n] = sh[g * R + n];\n";
    let (body, rest) = super::PROD_TILE_BODY
        .split_once(tail)
        .ok_or_else(|| crate::Error::Plan("product: the tile text changed".into()))?;
    if !rest.is_empty() {
        return Err(crate::Error::Plan("product: the tile text changed".into()));
    }
    let body = format!(
        "{body}    if (q >= G || r0 + q >= nrows) return;\n#endif\n    {{\n        uint row = r0 + q;\n        for (uint n = 0u; n < R; n++) acc[n] = sh[q * R + n];\n"
    );
    let src = super::tile_source(&key, &id, 32, &body)?;
    Ok(Some((key, id, src)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_choice::dense_variant;

    #[test]
    fn only_the_mixer_output_changes() -> Result<()> {
        let mut kernels = crate::kernels::for_test("only_the_mixer_output_changes");
        let p = ProdKey {
            cols: 1536,
            format: WeightFormat::int_e4m4(6),
            rows: 3,
            strict: true,
            plan: RowPlan {
                group_rows: 2,
                grid_width: 8,
                ..RowPlan::WIDE
            },
            variant: DenseVariant::Std,
            epilogue: Epilogue::Write {
                streams: 3,
                d: 3072,
                store_update: false,
            },
        };
        let forms = |n: &str| -> Result<Vec<(String, DenseVariant)>> {
            Ok(vec![(FORM.to_string(), dense_variant(n)?)])
        };
        for rows in [1, 2, 3, 4, 8] {
            for (name, g) in [("tile2-bfe", 2), ("tile4-bfe", 4), ("rowvec-g4-bfe", 4)] {
                let (key, id, s) = select(ProdKey { rows, ..p }, 3072, &forms(name)?)?.unwrap();
                assert_eq!(key.rows_per_unit(), g);
                assert!(id.ends_with("/narrow32") && s.contains(&id));
                assert!(s.contains("#define LS 32\n") && s.contains("#define NBLK 48\n"));
                assert!(s.contains("acc[n] = sh[q * R + n]"));
                if rows == 8 {
                    assert_eq!(name != "rowvec-g4-bfe", s.contains("acc[g * R + h + n]"));
                    if let Some(kernels) = &mut kernels {
                        kernels.compiler.spirv(&s)?;
                    }
                }
            }
        }
        let on = forms("tile4-bfe")?;
        assert!(select(p, 3072, &[])?.is_none());
        assert!(select(p, 3072, &forms("std")?)?.is_none());
        assert!(select(p, 3072, &forms("tile4")?)?.is_none());
        assert!(select(p, 3071, &on)?.is_none());
        assert!(select(ProdKey { cols: 3072, ..p }, 3072, &on)?.is_none());
        assert!(
            select(
                ProdKey {
                    plan: RowPlan::WIDE,
                    ..p
                },
                3072,
                &on
            )?
            .is_none()
        );
        assert!(
            select(
                ProdKey {
                    epilogue: Epilogue::Store,
                    ..p
                },
                3072,
                &on
            )?
            .is_none()
        );
        Ok(())
    }
}
