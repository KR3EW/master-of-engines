//! The weight kernel of the union attention with four heads per workgroup.
//!
//! Same functions and the same order of sums as
//! [`super::UnionKey::soft_glsl`]: 64 lanes over pairs of list entries, then
//! the pairwise tree. A lane reads the pairs of four heads and two steps
//! together, tests membership from registers, and rounds to FP16 with
//! integer arithmetic that covers exactly the weights' range `0..=1`.
use super::*;

/// Identifier and GLSL (unit: a row; `x`: 1, 2 or 4 workgroups share the
/// heads of a row).
pub fn source(key: &UnionKey) -> Result<(String, String)> {
    key.check()?;
    if key.shape.heads != 16 || key.u_cap() > 8192 || !key.u_cap().is_multiple_of(64) {
        return Err(Error::Plan("four-head weights: unsupported shape".into()));
    }
    let id = format!("pf16/attn-weights4/{}", key.id_tail());
    let mut o = header(LS_GLUE, true, &id);
    key.defs(&mut o);
    def(&mut o, "PAD", key.pad);
    o.push_str(&mathfn::glsl());
    o.push_str(BODY);
    Ok((id, o))
}

/// Words of the membership bits of a row.
pub(super) fn own_words(key: &UnionKey) -> u32 {
    key.u_cap() / 32
}

/// Extra words of the table buffer: membership bits of every row, behind
/// the words of [`UnionKey::tab_words`].
pub(super) fn extra_words(key: &UnionKey) -> u32 {
    key.batch * own_words(key)
}

fn supported(key: &UnionKey) -> Result<()> {
    key.check()?;
    if key.shape.heads != 16
        || key.tile != 4
        || key.u_cap() > 8192
        || !key.u_cap().is_multiple_of(64)
        // The partial peaks take the place of the queries, which the
        // packed products do not store.
        || u64::from(key.tiles() * key.tile_tokens() * (key.u_cap() / 64)) * 2 > key.ph_base()
    {
        return Err(Error::Plan(
            "peaks in the product: unsupported shape".into(),
        ));
    }
    Ok(())
}

fn own_defs(key: &UnionKey) -> String {
    format!(
        "#define TAB_OWN {}u\n#define OWNW {}u\n",
        key.tab_words(),
        own_words(key)
    )
}

/// The union kernel, also leaving one membership bit per row and entry of
/// the list.
pub(super) fn union_own(key: &UnionKey) -> Result<(String, String)> {
    supported(key)?;
    let (old, mut g) = key.union_glsl()?;
    let id = format!("{old}/own");
    if key.windowed() {
        for (from, to) in [
            (
                "shared uint bm[BMW];\n",
                format!("{}shared uint om[TILE * OWNW];\nshared uint bm[BMW];\n", own_defs(key)),
            ),
            (
                "    if (lane == 0u) total = 0u;\n",
                "    if (lane == 0u) total = 0u;\n    for (uint i = lane; i < TILE * OWNW; i += LS) om[i] = 0u;\n".into(),
            ),
            (
                "                if (i < wn) TAB.t[TAB_RK + u * TOPK + j] = pre[i] + uint(bitCount(bm[i] & ((1u << (s & 31u)) - 1u)));\n",
                "                if (i < wn) {\n                    uint r = pre[i] + uint(bitCount(bm[i] & ((1u << (s & 31u)) - 1u)));\n                    TAB.t[TAB_RK + u * TOPK + j] = r;\n                    atomicOr(om[t * OWNW + (r >> 5u)], 1u << (r & 31u));\n                }\n".into(),
            ),
            (
                "    if (lane == 0u) {\n        TAB.t[tile * 4u] = total;",
                "    for (uint i = lane; i < rows * OWNW; i += LS) TAB.t[TAB_OWN + row0 * OWNW + i] = om[i];\n    if (lane == 0u) {\n        TAB.t[tile * 4u] = total;".into(),
            ),
        ] {
            g = replace_once(&g, from, &to, "membership bits of a long context")?;
        }
        return Ok((id.clone(), g.replacen(&old, &id, 1)));
    }
    for (from, to) in [
        ("shared uint bm[BMW];\n", format!("{}shared uint om[TILE * OWNW];\nshared uint bm[BMW];\n", own_defs(key))),
        (
            "    for (uint i = lane; i < words; i += LS) bm[i] = 0u;\n",
            "    for (uint i = lane; i < words; i += LS) bm[i] = 0u;\n    for (uint i = lane; i < TILE * OWNW; i += LS) om[i] = 0u;\n".into(),
        ),
        (
            "            TAB.t[TAB_RK + u * TOPK + j] = pre[s >> 5u] + uint(bitCount(w & ((1u << (s & 31u)) - 1u)));\n",
            "            uint r = pre[s >> 5u] + uint(bitCount(w & ((1u << (s & 31u)) - 1u)));\n            TAB.t[TAB_RK + u * TOPK + j] = r;\n            atomicOr(om[t * OWNW + (r >> 5u)], 1u << (r & 31u));\n".into(),
        ),
        (
            "    if (lane == 0u) {\n        TAB.t[tile * 4u] = pre[words];",
            "    barrier();\n    for (uint i = lane; i < rows * OWNW; i += LS) TAB.t[TAB_OWN + row0 * OWNW + i] = om[i];\n    if (lane == 0u) {\n        TAB.t[tile * 4u] = pre[words];".into(),
        ),
    ] {
        g = replace_once(&g, from, &to, "membership bits")?;
    }
    Ok((id.clone(), g.replacen(&old, &id, 1)))
}

/// The product of queries and keys, also leaving per query row and 64 list
/// entries the largest product among the row's own entries. Taking a
/// maximum has no order, so the peak of a row does not depend on the cut.
pub(super) fn product_peaks(key: &UnionKey, v: &F16Variant) -> Result<(String, String)> {
    supported(key)?;
    let (old, mut g) = packed::product(&key.shape, v, false)?;
    if (v.tm(), v.tn(), v.frag_m, v.frag_n, v.subgroup) != (64, 64, 2, 1, 32) {
        return Err(Error::Plan("peaks in the product: unsupported tile".into()));
    }
    let id = format!("{old}/peaks-{}", key.id_tail());
    for (from, to) in [
        (
            "#extension GL_KHR_shader_subgroup_basic : require\n",
            "#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_clustered : require\n".to_string(),
        ),
        (
            "shared float scr_s[SGS * 256];\n",
            format!(
                "layout(std430, set = 0, binding = 4) buffer B4k {{ float k[]; }} PK;\n{}#define PKW {}u\nshared float best_s[128];\nshared float scr_s[SGS * 256];\n",
                own_defs(key),
                key.u_cap() / 64
            ),
        ),
        (
            "    uint slot = sgid * 256u;\n",
            r#"    uint slot = sgid * 256u;
    // A subgroup holds one row's 16 heads and 32 entries: one word of bits.
    uint tok_ = sgn * 16u;
    uint own_ = tok_ < nrows ? T.t[TAB_OWN + (tile_ * 4u + sgn) * OWNW + (r0 >> 5u) + sgm] : 0u;
    vec4 pk0_ = vec4(-3.0e38);
    vec4 pk1_ = vec4(-3.0e38);
"#
            .to_string(),
        ),
        (
            "            uint row = r0 + (sgm * FM + j) * 16u;\n",
            r#"            uint row = r0 + (sgm * FM + j) * 16u;
            coopMatStore(c, scr_s, slot, 16u, gl_CooperativeMatrixLayoutRowMajor);
            subgroupMemoryBarrierShared();
            subgroupBarrier();
            if (((own_ >> (j * 16u + (lane & 15u))) & 1u) != 0u) {
                uint a_ = slot + lane;
                pk0_ = max(pk0_, vec4(scr_s[a_], scr_s[a_ + 32u], scr_s[a_ + 64u], scr_s[a_ + 96u]));
                pk1_ = max(pk1_, vec4(scr_s[a_ + 128u], scr_s[a_ + 160u], scr_s[a_ + 192u], scr_s[a_ + 224u]));
            }
            subgroupMemoryBarrierShared();
            subgroupBarrier();
"#
            .to_string(),
        ),
    ] {
        g = replace_once(&g, from, &to, "peaks")?;
    }
    let end = g
        .trim_end()
        .strip_suffix('}')
        .ok_or_else(|| Error::Plan("peaks: end".into()))?;
    g = format!(
        r#"{end}
    // Token 2i + half of the subgroup's 16 rows: 16 lanes each, one entry.
    pk0_ = subgroupClusteredMax(pk0_, 16u);
    pk1_ = subgroupClusteredMax(pk1_, 16u);
    if ((lane & 15u) == 0u) {{
        uint b_ = sgm * 64u + tok_ + (lane >> 4u);
        for (uint i = 0u; i < 4u; i++) {{ best_s[b_ + 2u * i] = pk0_[i]; best_s[b_ + 8u + 2u * i] = pk1_[i]; }}
    }}
    barrier();
    if (tid < nrows) PK.k[(tile_ * TN + tid) * PKW + unit] = max(best_s[tid], best_s[64u + tid]);
}}
"#
    );
    Ok((id.clone(), g.replacen(&old, &id, 1)))
}

/// The weight kernel reading the partial peaks and the membership bits.
pub(super) fn weights_peaks(key: &UnionKey) -> Result<(String, String)> {
    supported(key)?;
    let (old, mut g) = source(key)?;
    let id = format!("pf16/attn-weights4p/{}", key.id_tail());
    let mut cut = |from: &str, to: &str, new: &str| -> Result<()> {
        let i = g
            .find(from)
            .ok_or_else(|| Error::Plan(format!("weights: {from}")))?;
        let j = g[i..]
            .find(to)
            .ok_or_else(|| Error::Plan(format!("weights: {to}")))?
            + i;
        g = format!("{}{new}{}", &g[..i], &g[j..]);
        Ok(())
    };
    cut(
        "shared uint mask[",
        "shared vec4 tr",
        &format!(
            "{}#define PKW (UCAP / 64u)\nshared uint mask[OWNW];\n",
            own_defs(key)
        ),
    )?;
    cut(
        "    uint cnt = ",
        "    uvec4 own = ",
        "    for (uint i = lane; i < (upad >> 5u); i += LS) mask[i] = TAB.t[TAB_OWN + u * OWNW + i];\n    barrier();\n",
    )?;
    cut(
        "        for (uint p = lane, k = 0u; p < np; p += 128u, k += 2u) {\n            LOAD(p)\n            if ((o & 1u)",
        "        barrier();\n        tr[lane] = pk;",
        r#"        for (uint i = lane; i < (upad >> 6u); i += LS) {
            uint a = (u * AH + g * 4u) * PKW + i;
            pk = max(pk, uintBitsToFloat(uvec4(XH.x[a], XH.x[a + PKW], XH.x[a + 2u * PKW], XH.x[a + 3u * PKW])));
        }
        // One rounding of the maximum is the maximum of the rounded.
        pk = pk * INV_ROOT;
"#,
    )?;
    Ok((id.clone(), g.replacen(&old, &id, 1)))
}

/// The kernel's FP16 rounding of a weight `0..=1`: bits and value.
pub fn round(v: f32) -> (u16, f32) {
    let x = v.to_bits();
    if v >= f32::from_bits(0x3880_0000) {
        let h = (x + 0xfff + ((x >> 13) & 1)) >> 13;
        ((h - 0x1c000) as u16, f32::from_bits(h << 13))
    } else {
        let t = v + 0.5;
        ((t.to_bits() - 0x3f00_0000) as u16, t - 0.5)
    }
}

const BODY: &str = r#"
layout(std430, set = 0, binding = 3) readonly buffer B3w { vec2 v[]; } LV;
shared uint mask[UCAP / 32u];
shared vec4 tr[64];
shared vec4 ts[8];
// det_exp for x <= 0, by component.
vec4 exp4(vec4 x0) {
    vec4 x = max(x0, vec4(M_EXP_LO));
    precise vec4 kf = floor(x * M_LOG2E + 0.5);
    precise vec4 r = (x - kf * M_LN2_HI) - kf * M_LN2_LO;
    precise vec4 q = vec4(M_F7);
    q = q * r + M_F6;
    q = q * r + M_F5;
    q = q * r + M_F4;
    q = q * r + M_F3;
    q = q * r + M_F2;
    precise vec4 r2 = r * r;
    precise vec4 p = (q * r2 + r) + 1.0;
    precise vec4 y = p * uintBitsToFloat(uvec4(ivec4(kf) + 127) << 23u);
    return mix(y, vec4(0.0), lessThan(x0, vec4(M_EXP_LO)));
}
// FP16 bits of weights 0..=1 (nearest, ties to even) and their values.
uvec4 half4(vec4 v, out vec4 back) {
    uvec4 x = floatBitsToUint(v);
    uvec4 n = (x + 0xfffu + ((x >> 13u) & 1u)) >> 13u;
    precise vec4 t = v + 0.5;
    precise vec4 s = t - 0.5;
    bvec4 low = lessThan(v, vec4(uintBitsToFloat(0x38800000u)));
    back = mix(uintBitsToFloat(n << 13u), s, low);
    return mix(n - 0x1c000u, floatBitsToUint(t) - 0x3f000000u, low);
}
#define SUM8(A) ((((A(0u)) + (A(4u))) + ((A(2u)) + (A(6u)))) + (((A(1u)) + (A(5u))) + ((A(3u)) + (A(7u)))))
#define TR(i) tr[lane + 8u * i]
#define TS(i) ts[i]
#define LOAD(q) \
    vec2 a0 = LV.v[l0 + q], a1 = LV.v[l0 + LP + q], a2 = LV.v[l0 + 2u * LP + q], a3 = LV.v[l0 + 3u * LP + q]; \
    uint q1 = min(q + 64u, np - 1u); \
    vec2 b0 = LV.v[l0 + q1], b1 = LV.v[l0 + LP + q1], b2 = LV.v[l0 + 2u * LP + q1], b3 = LV.v[l0 + 3u * LP + q1]; \
    precise vec4 x0 = vec4(a0.x, a1.x, a2.x, a3.x) * INV_ROOT; \
    precise vec4 x1 = vec4(a0.y, a1.y, a2.y, a3.y) * INV_ROOT; \
    precise vec4 x2 = vec4(b0.x, b1.x, b2.x, b3.x) * INV_ROOT; \
    precise vec4 x3 = vec4(b0.y, b1.y, b2.y, b3.y) * INV_ROOT; \
    uint o = own[k >> 4u] >> (2u * (k & 15u));
#define TAKE(x, bit, h) \
    uvec4 h = uvec4(0u); \
    if ((o & bit) != 0u) { precise vec4 df = x - peak; vec4 w; h = half4(exp4(df), w); acc += w; }
void main() {
    uint lane = gl_LocalInvocationID.x;
    uint u = UNIT;
    if (u >= NQ) return;
    uint tile = u / TILE;
    uint U = TAB.t[tile * 4u];
    uint upad = (U + 63u) & ~63u;
    uint np = upad >> 1u;
    uint cnt = pc.p[5] + pc.p[9] + u + 1u;
    uint J = min(cnt, TOPK);
    for (uint i = lane; i < (upad >> 5u); i += LS) mask[i] = 0u;
    barrier();
    for (uint j = lane; j < J; j += LS) {
        uint r = TAB.t[TAB_RK + u * TOPK + j];
        atomicOr(mask[r >> 5u], 1u << (r & 31u));
    }
    barrier();
    uvec4 own = uvec4(0u);
    for (uint p = lane, k = 0u; p < np; p += 64u, k++) {
        own[k >> 4u] |= ((mask[p >> 4u] >> (2u * (p & 15u))) & 3u) << (2u * (k & 15u));
    }
    const uint LP = (UCAP + PAD) >> 1u;
    for (uint g = gl_WorkGroupID.x; g < AH / 4u; g += gl_NumWorkGroups.x) {
        uint l0 = (u * AH + g * 4u) * LP;
        precise vec4 pk = vec4(NEG_BIG);
        for (uint p = lane, k = 0u; p < np; p += 128u, k += 2u) {
            LOAD(p)
            if ((o & 1u) != 0u) pk = max(pk, x0);
            if ((o & 2u) != 0u) pk = max(pk, x1);
            if ((o & 4u) != 0u) pk = max(pk, x2);
            if ((o & 8u) != 0u) pk = max(pk, x3);
        }
        barrier();
        tr[lane] = pk;
        barrier();
        if (lane < 8u) {
            vec4 m = TR(0u);
            for (uint i = 1u; i < 8u; i++) m = max(m, TR(i));
            ts[lane] = m;
        }
        barrier();
        vec4 peak = ts[0];
        for (uint i = 1u; i < 8u; i++) peak = max(peak, ts[i]);
        precise vec4 acc = vec4(0.0);
        uint pb = (PH_BASE >> 1u) + l0;
        for (uint p = lane, k = 0u; p < np; p += 128u, k += 2u) {
            LOAD(p)
            TAKE(x0, 1u, h0)
            TAKE(x1, 2u, h1)
            TAKE(x2, 4u, h2)
            TAKE(x3, 8u, h3)
            uvec4 e = h0 | (h1 << 16u);
            for (uint i = 0u; i < 4u; i++) XH.x[pb + i * LP + p] = e[i];
            if (p + 64u < np) {
                e = h2 | (h3 << 16u);
                for (uint i = 0u; i < 4u; i++) XH.x[pb + i * LP + p + 64u] = e[i];
            }
        }
        barrier();
        tr[lane] = acc;
        barrier();
        if (lane < 8u) { precise vec4 m = SUM8(TR); ts[lane] = m; }
        barrier();
        if (lane < 4u) {
            precise vec4 m = SUM8(TS);
            TAB.t[TAB_DEN + u * AH + g * 4u + lane] = floatBitsToUint(m[lane]);
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_covers_every_weight() {
        // Everything below 2^-26 rounds to zero: a coarse walk there.
        let small = (0..0x3280_0000u32).step_by(4093);
        for bits in small.chain(0x3280_0000..=1f32.to_bits()) {
            let v = f32::from_bits(bits);
            let h = f2h(v);
            let (g, w) = round(v);
            assert!(g == h && w.to_bits() == h2f(h).to_bits(), "{bits:08x}");
        }
    }

    #[test]
    fn kernels_are_generated() {
        let key = UnionKey {
            shape: AttnShape::NANO,
            context: 20480,
            batch: 256,
            tile: 4,
            pad: Products::Peaks(DENSE_WHX).pad(),
        };
        for (id, g) in [
            union_own(&key).unwrap(),
            product_peaks(&key, &DENSE_WHX).unwrap(),
            weights_peaks(&key).unwrap(),
        ] {
            assert!(g.contains(&id) && id.contains("-p192"), "{id}");
        }
        for context in [1 << 17, 1 << 18, 1 << 20] {
            let long = UnionKey { context, ..key };
            let (id, g) = union_own(&long).unwrap();
            assert!(g.contains(&id) && g.contains("atomicOr(om["), "{id}");
            let r = long.requirements(&Products::Peaks(DENSE_WHX));
            assert!(r.shared_bytes <= 1 << 16, "{r:?}");
        }
        // Nothing but the tables grows with the bits; the rows of products
        // and weights stop being a power of two apart.
        let plain = UnionKey { pad: 0, ..key };
        let more = key.bytes_for(&Products::Peaks(DENSE_WHX))
            - plain.bytes_for(&Products::Packed(DENSE_WHX));
        assert_eq!(more, 4096 * 192 * 6 + 4 * u64::from(extra_words(&key)));
        assert!(!key.row_step().is_power_of_two());
        assert!(product_peaks(&key, &packed::WIDE).is_err());
        assert!(key.soft_glsl().is_err());
    }
}
