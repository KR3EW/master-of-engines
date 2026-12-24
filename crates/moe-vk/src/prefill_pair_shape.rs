//! Other schedules of the packed expert pair `h128v`: the same products and sums in the same
//! order, so the same bits. What changes is when the fragments are loaded and from where.
use super::*;

/// Schedule of one kernel of the pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// Token fragments loaded together before they are multiplied: 1 or 4. A tile whose fragments
    /// do not fill a group loads the rest one by one.
    pub group: u32,
    /// The next batch of weights is loaded before the products of the current one.
    pub prefetch: bool,
    /// Down-projection: the activations come straight from the caches instead of through
    /// workgroup memory. Needs 15 readable rows after the last pair.
    pub direct: bool,
    /// The rows of the matrix fill the workgroups, so no lane asks whether its row exists.
    pub full: bool,
    /// Weights are decoded with a product of two FP16 numbers, the value of the code and the
    /// scale, instead of a sum in the exponent field. The product is exact or rounded once, like
    /// the conversion from FP32 it stands for.
    pub product: bool,
}

/// The schedule of the pair as it is.
pub const fn today(up: bool) -> Shape {
    Shape {
        group: 1,
        prefetch: !up,
        direct: up,
        full: false,
        product: false,
    }
}

/// The schedule of `prefill.expert_lean`: whole workgroups, weights by a product of FP16 numbers,
/// and four fragments at a time where they come from the caches. Registers and waves in flight
/// stay as they are.
pub const fn lean(up: bool) -> Shape {
    Shape {
        group: if up { 4 } else { 1 },
        full: true,
        product: true,
        ..today(up)
    }
}

const STEP: &str = r#"            [[unroll]] for (uint i = 0u; i < FN; i++) { \
                if (i < units) { \
                    if (F_ON(b, t)) LOADA(i, (kslab0) + t * 16u, (b) * KDW + t * 16u); \
                    [[unroll]] for (uint j = 0u; j < FM; j++) MMA(i, j); \
                } \
            } \
"#;

const GROUPS: &str = r#"            [[unroll]] for (uint g = 0u; g < FN; g += 4u) { \
                if (g + 4u <= units) { \
                    [[unroll]] for (uint i = g; i < g + 4u; i++) LOADA(i, (kslab0) + t * 16u, (b) * KDW + t * 16u); \
                    [[unroll]] for (uint i = g; i < g + 4u; i++) { [[unroll]] for (uint j = 0u; j < FM; j++) MMA(i, j); } \
                } else { \
                    [[unroll]] for (uint i = g; i < g + 4u; i++) { \
                        if (i < units) { \
                            LOADA(i, (kslab0) + t * 16u, (b) * KDW + t * 16u); \
                            [[unroll]] for (uint j = 0u; j < FM; j++) MMA(i, j); \
                        } \
                    } \
                } \
            } \
"#;

const DIRECT: &str = "#define LOADA(i, kslab, kabs) coopMatLoad(fa[i], XH.x, (pc.p[4]+(p0+(i)*16u)*COLS+(kabs))>>3u, COLS>>3u, gl_CooperativeMatrixLayoutRowMajor)";

/// The kernel of the pair with another schedule. `src` is the source of `h128v` before or after
/// the change of the weight record.
pub fn shaped((id, mut s): (String, String), up: bool, shape: Shape) -> Result<(String, String)> {
    let now = today(up);
    if shape == now {
        return Ok((id, s));
    }
    if !matches!(shape.group, 1 | 4) || (up && !shape.direct) {
        return Err(Error::Plan(format!("expert pair: no schedule {shape:?}")));
    }
    let mut change = |old: &str, new: &str| -> Result<()> {
        if s.matches(old).count() != 1 {
            return Err(Error::Plan(format!("expert schedule: {old}")));
        }
        s = s.replacen(old, new, 1);
        Ok(())
    };
    if shape.group == 4 {
        change(STEP, GROUPS)?;
    }
    if shape.prefetch != now.prefetch {
        change(
            &format!("#define PREFETCH {}", u32::from(now.prefetch)),
            &format!("#define PREFETCH {}", u32::from(shape.prefetch)),
        )?;
    }
    if shape.full {
        // 4096 rows are 32 workgroups of 128, 768 rows are 3 of 256.
        change(
            if up {
                "bool ok_ = row_ < MROWS; \\"
            } else {
                "bool ok_ = m8_ * 8u < MROWS; \\"
            },
            "const bool ok_ = true; \\",
        )?;
    }
    if shape.product {
        change(
            "    if (e == 0u) return m == 0u ? sgn : (sgn | 0x0400u) - 1u;\n    return (sgn | ((e + 1u) << 10u) | (m << 9u)) - 1u;",
            "    if (e == 0u) return m == 0u ? sgn : sgn | 0x3800u;\n    return sgn | ((e + 14u) << 10u) | (m << 9u);",
        )?;
        if up {
            change(
                "            bool zero_ = sb_ <= ZERO_HI; \\\n            if (zero_ || (sb_ >= FAST_LO && sb_ <= FAST_HI)) { \\\n                uint s101_ = zero_ ? 0u : ((((sb_ - FAST_LO) << 10u) + 1u) & 0x7fffu); \\\n                uint vm_ = zero_ ? 0x80008000u : 0xffffffffu; \\\n",
                "            if (sb_ <= ZERO_HI || (sb_ >= 103u && sb_ <= FAST_HI)) { \\\n                float16_t fs_ = float16_t(uintBitsToFloat(sb_ << 23u)); \\\n",
            )?;
            change(
                "#define TAB(c, sh) (mxt[((c) >> (sh)) & 255u] & vm_)",
                "#define TAB(c, sh) mxt[((c) >> (sh)) & 255u]",
            )?;
            change(
                "PUT4(sw, h_, D2(v0_), D2(v1_)); \\",
                "PUTF4(sw, h_, f16vec4(unpackFloat2x16(v0_) * fs_, unpackFloat2x16(v1_) * fs_)); \\",
            )?;
            change(
                "PUT4(sw, h_ + 4u, D2(v2_), D2(v3_)); \\",
                "PUTF4(sw, h_ + 4u, f16vec4(unpackFloat2x16(v2_) * fs_, unpackFloat2x16(v3_) * fs_)); \\",
            )?;
        } else {
            // Both scale bytes of a pair of rows as FP16 numbers: exponent field byte - 112.
            change(
                "uint ss_ = ((pr_ & 255u) << 10u) + ((pr_ >> 8u) << 26u) + SS_K; \\",
                "uint ss_ = ((pr_ & 255u) << 10u) + ((pr_ >> 8u) << 26u) - 0xC001C000u; \\",
            )?;
            change(
                "decoded_[r] = DX(v_, ss_); \\",
                "decoded_[r] = packFloat2x16(unpackFloat2x16(v_) * unpackFloat2x16(ss_)); \\",
            )?;
        }
    }
    if !up && shape.direct {
        change(
            "#define LOADA(i, kslab, kabs) coopMatLoad(fa[i], sa, ((i) * 16u * ASTR + (kslab)) >> 2u, ASTR >> 2u, gl_CooperativeMatrixLayoutRowMajor)",
            &format!("{DIRECT}\n#undef WAVE_DONE\n#define WAVE_DONE WAVE_SYNC"),
        )?;
        change("shared f16vec4 sa[ASIZE_H / 4u];", "")?;
        let from = s
            .find("    for (uint s = 0u; s < COLS / KDA; s++) {")
            .ok_or_else(|| Error::Plan("expert schedule: slabs".into()))?;
        let end = "        barrier();\n    }\n\n#endif";
        let to = s[from..]
            .find(end)
            .ok_or_else(|| Error::Plan("expert schedule: end of the slabs".into()))?;
        s.replace_range(
            from..from + to + end.len(),
            "    for (uint b = 0u; b < NBATCH; b++) { BATCH(b, 0u); }\n#endif",
        );
    }
    let id = format!(
        "{id}/g{}{}{}{}{}",
        shape.group,
        if shape.prefetch { "-pf" } else { "" },
        if shape.direct { "-dx" } else { "" },
        if shape.full { "-full" } else { "" },
        if shape.product { "-mul" } else { "" }
    );
    Ok((id, s))
}

#[cfg(test)]
mod tests {
    use super::*;
    const NANO: ExpertShape = ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };

    /// FP16 bits of a code at scale 1, as the table of the kernel has them.
    fn entry(c: u16) -> u16 {
        let (e, m, sign) = ((c >> 1) & 3, c & 1, (c & 8) << 12);
        match (e, m) {
            (0, 0) => sign,
            (0, _) => sign | 0x3800,
            _ => sign | ((e + 14) << 10) | (m << 9),
        }
    }

    /// Nearest FP16 number, ties to even, of a value the products can reach.
    fn half(x: f64) -> f64 {
        let a = x.abs();
        if a == 0.0 {
            return x;
        }
        let e = (a.log2().floor() as i32).max(-14);
        let step = 2f64.powi(e - 10);
        let r = (a / step).round_ties_even() * step;
        (if r >= 65536.0 { f64::INFINITY } else { r }).copysign(x)
    }

    fn value(b: u16) -> f64 {
        let (e, m) = (i32::from((b >> 10) & 31), f64::from(b & 1023));
        let a = if e == 0 {
            m * 2f64.powi(-24)
        } else {
            (1024.0 + m) * 2f64.powi(e - 25)
        };
        if b >> 15 == 1 { -a } else { a }
    }

    #[test]
    fn a_product_decodes_like_the_conversion() {
        // Bytes the first product takes the short way for: all but 2^-27, 2^-26 and 2^-25.
        for byte in (1..=99).chain(103..=140) {
            let scale = 2f64.powi(byte - 127);
            for code in 0..16u16 {
                let v = value(entry(code));
                let (long, short) = (half(v * scale), half(v * half(scale)));
                assert_eq!(long.to_bits(), short.to_bits(), "scale {byte}, code {code}");
            }
        }
        // The three left out would differ: their scale is no FP16 number.
        assert!((100..=102).any(|b| {
            let s = 2f64.powi(b - 127);
            (0..16).any(|c| half(value(entry(c)) * s) != half(value(entry(c)) * half(s)))
        }));
        // The second product: both scale bytes of a pair in the exponent fields.
        for (a, b) in [(114u32, 140u32), (140, 114), (127, 120)] {
            let two = (a << 10).wrapping_add(b << 26).wrapping_sub(0xC001_C000);
            assert_eq!(value(two as u16), 2f64.powi(a as i32 - 127));
            assert_eq!(value((two >> 16) as u16), 2f64.powi(b as i32 - 127));
        }
    }

    #[test]
    fn schedules_change_only_what_they_name() {
        for up in [true, false] {
            let code = record::vector_source(NANO, up).unwrap();
            assert_eq!(shaped(code.clone(), up, today(up)).unwrap(), code);
            let (id, s) = shaped(code.clone(), up, lean(up)).unwrap();
            assert!(id != code.0 && s.contains("const bool ok_ = true;"));
            // The text holds both sides; only that of this one changed.
            let old = ["D2(v0_)", "DX(v_, ss_)"].map(|a| s.contains(a));
            assert_eq!(old, [!up, up]);
            assert_eq!(s.matches("coopMatMulAdd").count(), 1);
            // Beside the other changes of the pair.
            let spaced = record::spaced(code.clone(), up).unwrap();
            let both = shaped(spaced, up, lean(up)).unwrap();
            assert!(both.0.contains("/spaced"));
            small::without_small(both.clone()).unwrap();
            if let Some(kernels) = crate::kernels::for_test("expert schedules") {
                for s in [s, both.1] {
                    spirv(&kernels, &s).unwrap();
                }
            }
        }
        let bad = Shape {
            group: 3,
            ..today(true)
        };
        assert!(shaped(record::vector_source(NANO, true).unwrap(), true, bad).is_err());
    }
}
