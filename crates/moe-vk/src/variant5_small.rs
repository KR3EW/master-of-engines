//! Fifth-round variant of the router: the rows of a pass select their
//! experts side by side (one group of 64 lanes per row) instead of one after
//! the other. Every row's selection is the one of
//! [`crate::variant4::small`]'s `router-reg` (keys in registers, each of the
//! `top_k` choices a maximum over the row's lanes in a total order: larger
//! key first, ties to the lower index, NaN as `+inf`), so any reduction
//! order gives the same expert; the weights and the item table are written
//! with the same values as by the standard router.

use crate::error::{Error, Result};
use crate::kernelgen::ITEM_WORDS;
use crate::trunk::MAX_STAGE;
use crate::trunkgen::RouterTables;
use crate::variant::rig::KernelSrc;
use crate::variant3::gdp::common_head;
use crate::variant4::small::SmallShape;
use std::fmt::Write as _;

/// Lanes per row of the side-by-side router.
pub const ROW_LANES: u32 = 64;

/// The side-by-side router for the shape (local size `64 * MAX_STAGE`).
pub fn router_rows(sh: &SmallShape) -> Result<KernelSrc> {
    let (ne, k) = (sh.experts, sh.top_k);
    if !ne.is_multiple_of(ROW_LANES) || !(1..=32).contains(&k) || k > ne || ne / ROW_LANES > 32 {
        return Err(Error::Plan(
            "router: experts a multiple of 64, at most 2048".into(),
        ));
    }
    let t = RouterTables {
        experts: ne,
        top_k: k,
    };
    let ls = ROW_LANES * MAX_STAGE;
    let id = format!("variant5/router/e{ne}-k{k}/ls{ls}/rows");
    let mut s = common_head(&id, ls, false);
    s.insert_str(
        s.find("// generated").unwrap_or(0),
        "#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_shuffle : require\n",
    );
    for (name, v) in [
        ("NE", ne),
        ("TOPK", k),
        ("RL", ROW_LANES),
        ("NPL", ne / ROW_LANES),
        ("RMAX", MAX_STAGE),
        ("ITEM_WORDS", ITEM_WORDS),
        ("MIXW", t.mix_words()),
        ("T_ITEMS", t.items()),
        ("T_MIX", t.mix()),
        ("T_KEYS", t.keys()),
        ("T_CHOSEN", t.chosen()),
    ] {
        let _ = writeln!(s, "#define {name} {v}");
    }
    s.push_str(&crate::mathfn::glsl());
    s.push_str(ROUTER_ROWS_BODY);
    Ok(KernelSrc { id, glsl: s })
}

const ROUTER_ROWS_BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { float f[]; } F;
layout(std430, set = 0, binding = 2) buffer B2 { uint t[]; } T;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
#define NONE 0xFFFFFFFFu

shared float sp[RMAX * NE];
shared uint sel[RMAX * TOPK];
shared uint ord[RMAX * TOPK];
shared float wb[64];
shared uint wi[64];

bool better(float ok, uint oi, float bk, uint bi) {
    return oi != NONE && (bi == NONE || ok > bk || (ok == bk && oi < bi));
}

void main() {
    uint lid = gl_LocalInvocationID.x;
    uint n = lid / RL;
    uint lane = lid % RL;
    uint m = min(pc.p[10] == 0u ? LIVE : P.p[pc.p[10]], RMAX);
    bool on = n < m;
    uint tb = pc.p[4];
    float kv[NPL];
    for (uint j = 0u; j < NPL; j++) kv[j] = 0.0;
    if (on) {
        uint lb = pc.p[1] + n * pc.p[2];
        for (uint j = 0u; j < NPL; j++) {
            uint e = lane + j * RL;
            float pv = det_sigmoid(F.f[lb + e]);
            precise float key = pv + PF(pc.p[3] + e);
            sp[n * NE + e] = pv;
            T.t[tb + T_KEYS + n * NE + e] = floatBitsToUint(key);
            precise float r = isnan(key) ? uintBitsToFloat(0x7f800000u) : key + 0.0;
            kv[j] = r;
        }
    }
    uint taken = 0u;
    // Subgroups per row (rows are whole subgroups: 64 lanes, subgroups of
    // at most 64).
    uint spr = max(RL / gl_SubgroupSize, 1u);
    barrier();
    for (uint i = 0u; i < TOPK; i++) {
        float best = 0.0;
        uint bidx = NONE;
        if (on) {
            for (uint j = 0u; j < NPL; j++) {
                if ((taken & (1u << j)) != 0u) continue;
                uint e = lane + j * RL;
                if (bidx == NONE || kv[j] > best) { best = kv[j]; bidx = e; }
            }
        }
        for (uint s = 1u; s < gl_SubgroupSize && s < RL; s <<= 1u) {
            float ob = subgroupShuffleXor(best, s);
            uint oi = subgroupShuffleXor(bidx, s);
            if (better(ob, oi, best, bidx)) { best = ob; bidx = oi; }
        }
        if (spr > 1u) {
            if (gl_SubgroupInvocationID == 0u) { wb[gl_SubgroupID] = best; wi[gl_SubgroupID] = bidx; }
            barrier();
            for (uint g = n * spr; g < (n + 1u) * spr; g++) {
                if (better(wb[g], wi[g], best, bidx)) { best = wb[g]; bidx = wi[g]; }
            }
            barrier();
        }
        if (on) {
            uint e = bidx;
            if (e % RL == lane) taken |= 1u << (e / RL);
            if (lane == 0u) {
                sel[n * TOPK + i] = e;
                T.t[tb + T_CHOSEN + n * TOPK + i] = e;
            }
        }
    }
    if (on && lane == 0u) {
        precise float total = 0.0;
        for (uint i = 0u; i < TOPK; i++) total += sp[n * NE + sel[n * TOPK + i]];
        float inv = det_recip(total);
        uint mb = tb + T_MIX + n * MIXW;
        T.t[mb] = TOPK;
        T.t[mb + 1u] = 0u;
        for (uint i = 0u; i < TOPK; i++) {
            precise float sw = uintBitsToFloat(pc.p[7]) * sp[n * NE + sel[n * TOPK + i]];
            precise float w = sw * inv;
            T.t[mb + 3u + 2u * i] = floatBitsToUint(w);
        }
    }
    barrier();
    if (lid != 0u) return;
    uint cnt = 0u;
    for (uint r = 0u; r < m; r++) {
        for (uint i = 0u; i < TOPK; i++) {
            uint key = (sel[r * TOPK + i] << 3u) | r;
            uint j = cnt;
            while (j > 0u && ord[j - 1u] > key) { ord[j] = ord[j - 1u]; j--; }
            ord[j] = key;
            cnt++;
        }
    }
    uint items = 0u;
    uint prev = NONE;
    uint ib = 0u;
    uint c = 0u;
    for (uint k = 0u; k < cnt; k++) {
        uint e = ord[k] >> 3u;
        uint r = ord[k] & 7u;
        if (e != prev) {
            ib = tb + T_ITEMS + items * ITEM_WORDS;
            T.t[ib] = pc.p[5] + e * pc.p[6];
            T.t[ib + 1u] = 0u;
            T.t[ib + 2u] = k;
            T.t[ib + 3u] = 0u;
            items++;
            prev = e;
            c = 0u;
        }
        for (uint j = c; j < RMAX; j++) T.t[ib + 4u + j] = r;
        c++;
        T.t[ib + 1u] = c;
        for (uint i = 0u; i < TOPK; i++) {
            if (sel[r * TOPK + i] == e) T.t[tb + T_MIX + r * MIXW + 2u + 2u * i] = k;
        }
    }
    T.t[tb + 0u] = pc.p[8];
    T.t[tb + 1u] = items;
    T.t[tb + 2u] = 1u;
    T.t[tb + 4u] = pc.p[9];
    T.t[tb + 5u] = items;
    T.t[tb + 6u] = 1u;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_side_by_side_router_generates() {
        let k = router_rows(&SmallShape::NANO).unwrap();
        assert!(k.glsl.contains("ROUTER") || k.glsl.contains("void main"));
        assert!(k.id.contains("rows"));
    }
}
