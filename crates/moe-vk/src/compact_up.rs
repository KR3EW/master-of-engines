//! Narrow latent projection with a stream-write epilogue.
use super::{DenseVariant, Epilogue, ProdKey, Result, RowPlan, TrunkKey, WeightFormat};

/// Form key for the explicit 32-lane specialization (`tile4-bfe` or `std`).
pub const FORM: &str = "i5-e4m4/c768/m3072/compact-write";

/// Return the key used for the grid and the pipeline source, if enabled.
pub fn select(
    p: ProdKey,
    m: u32,
    forms: &[(String, DenseVariant)],
) -> Result<Option<(ProdKey, String, String)>> {
    if m != 3072
        || p.cols != 768
        || p.format != WeightFormat::int_e4m4(5)
        || p.plan != RowPlan::WIDE
        || !p.strict
        || !(2..=4).contains(&p.rows)
        || !matches!(
            p.epilogue,
            Epilogue::WriteAdd {
                streams: 3,
                d: 3072,
                store_update: false
            }
        )
    {
        return Ok(None);
    }
    let Some((_, variant)) = forms.iter().find(|(form, _)| form == FORM) else {
        return Ok(None);
    };
    if *variant != crate::kernel_choice::dense_variant("tile4-bfe")? {
        return Ok(None);
    }
    let key = ProdKey {
        variant: *variant,
        ..p
    };
    let id = format!("{}/compact32", TrunkKey::Prod(key).id());
    let src = super::tile_source(&key, &id, 32, BODY)?;
    Ok(Some((key, id, src)))
}
// With 24 blocks the second half of the 64-lane tree contains only +0.
// Keep that first add explicit. Only the last five steps need shared memory.
const BODY: &str = r#"
// Exactly one 32-coefficient block per physical lane. Logical lanes
// 0..63, including the implicit zero slots of the short product, retain
// the existing accumulation and reduction order. One plane per output.
shared float pieces[GR * LS];
void main() {
    uint q = gl_LocalInvocationID.x;
    uint r0 = (FIRST + gl_WorkGroupID.y) * G;
    uint nrows = pc.p[1];
    uint m = max(LIVE, 1u);
    PREC float acc[R];
    PREC vec4 t[GR];
    for (uint e = 0u; e < GR; e++) t[e] = vec4(0.0);
    if (q < NBLK) {
        float scales[G];
        for (uint g = 0u; g < G; g++) {
            uint cb = pc.p[2] + min(r0 + g, nrows - 1u) * ROW_WORDS;
            for (uint i = 0u; i < BITS; i++) blk[g * BITS + i] = W.w[cb + q * BITS + i];
            scales[g] = BLOCK_SCALE(cb + CODE_WORDS, q);
        }
        for (uint j = 0u; j < 8u; j++) {
            vec4 x[R];
            for (uint n = 0u; n < R; n++) {
                uint xb = (pc.p[4] + min(n, m - 1u) * pc.p[5]) >> 2u;
                x[n] = XV.x[xb + q * 8u + j];
            }
            for (uint g = 0u; g < G; g++) {
                vec4 v = DEC4(g * BITS, j);
                for (uint n = 0u; n < R; n++) {
                    PREC vec4 product = v * x[n];
                    t[g * R + n] += product;
                }
            }
        }
        for (uint e = 0u; e < GR; e++) {
            PREC float sum = (t[e].x + t[e].y) + (t[e].z + t[e].w);
            PREC float scaled = sum * scales[e / R];
            PREC float first = (0.0 + scaled) + 0.0;
            pieces[e * LS + q] = first;
        }
    } else {
        for (uint e = 0u; e < GR; e++) pieces[e * LS + q] = 0.0;
    }
    barrier();
    for (uint span = min(uint(LS), 64u) >> 1u; span != 0u; span >>= 1u) {
        if (q < span) {
            for (uint e = 0u; e < GR; e++) pieces[e * LS + q] += pieces[e * LS + q + span];
        }
        barrier();
    }
    if (q >= G || r0 + q >= nrows) return;
    {
        uint row = r0 + q;
        for (uint n = 0u; n < R; n++) acc[n] = pieces[(q * R + n) * LS];
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel_choice::dense_variant;
    #[test]
    fn exact_forms_only() -> Result<()> {
        let forms = [(FORM.to_string(), dense_variant("tile4-bfe")?)];
        for rows in [1, 2, 3, 4, 8] {
            let p = ProdKey {
                cols: 768,
                format: WeightFormat::int_e4m4(5),
                rows,
                strict: true,
                plan: RowPlan::WIDE,
                variant: DenseVariant::Std,
                epilogue: Epilogue::WriteAdd {
                    streams: 3,
                    d: 3072,
                    store_update: false,
                },
            };
            assert!(select(p, 3072, &[])?.is_none());
            assert!(select(p, 3072, &[(FORM.into(), DenseVariant::Std)])?.is_none());
            assert!(select(p, 3071, &forms)?.is_none());
            assert!(
                select(
                    ProdKey {
                        epilogue: Epilogue::Store,
                        ..p
                    },
                    3072,
                    &forms
                )?
                .is_none()
            );
            let picked = select(p, 3072, &forms)?;
            if (2..=4).contains(&rows) {
                let (key, id, s) = picked.unwrap();
                assert_eq!(key.rows_per_unit(), 4);
                assert!(id.ends_with("/compact32"));
                assert!(s.contains("#define LS 32\n"));
                assert!(s.contains("#define NBLK 24\n"));
            } else {
                assert!(picked.is_none());
            }
        }
        Ok(())
    }
}
