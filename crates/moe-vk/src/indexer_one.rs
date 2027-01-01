//! The selection after the index scores in one kernel: what `idx-hist` (twice), `idx-count`,
//! `idx-compact` and `attn-address` do behind a barrier each, for contexts one workgroup per row
//! can look through.
//!
//! Every step works on whole numbers, so no sum has an order that could change: the same
//! positions in the same places, and the same addresses. Above [`MOST`] positions, with packed
//! stores and with the sieve the separate kernels stay.
use super::{AttnLayout, SKEY};
use crate::kernelgen::header;
use crate::requires::Requires;

/// Most positions of a conversation. The counts of two prefix sums share a word up to 65535.
pub const MOST: u32 = 32_768;
/// Lanes per workgroup.
const LANES: u32 = 256;

/// What the kernel needs from the device.
pub const NEEDS: Requires = Requires {
    min_subgroup: 0,
    subgroup_ops: 0,
    shared_bytes: (2048 + 2 * (MOST / 32) + 2 * LANES + 2) * 4,
};

/// Whether a layout can have it.
pub fn fits(l: &AttnLayout) -> bool {
    l.page == 256
        && !l.store.packed()
        && l.max_pages * l.page <= MOST
        && l.shape.topk <= l.max_pages * l.page
}

/// Whether a device can run it.
pub fn runs_on(c: &crate::device::Capabilities) -> bool {
    NEEDS.unmet(&c.limits()).is_none()
        && c.max_work_group_invocations >= LANES
        && c.max_work_group_size[0] >= LANES
}

/// Cache key and source. Unit = one row.
pub fn source(l: &AttnLayout) -> (String, String) {
    let id = format!("idx-select/{}", l.name());
    let mut s = header(LANES, true, &id);
    s.push_str(&l.defines());
    s.push_str(&format!("#define MOST {MOST}\n"));
    s.push_str(SKEY);
    s.push_str(BODY);
    (id, s)
}

const BODY: &str = r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { vec4 s[]; } SC;
layout(std430, set = 0, binding = 2) readonly buffer B2 { uint h[]; } H;
layout(std430, set = 0, binding = 3) readonly buffer B3 { uint t[]; } T;
layout(std430, set = 0, binding = 4) writeonly buffer B4 { uint s[]; } SEL;
layout(std430, set = 0, binding = 5) writeonly buffer B5 { uint t[]; } MAP;
#define BINS (2048u / LS)
#define WORDS (MOST / 32u / LS)
shared uint bin[2048];
shared uint over[MOST / 32u];
shared uint same[MOST / 32u];
shared uint sums[2u * LS];
shared uint g_digit;
shared uint g_above;

// The bin with the element of rank `need`, counted from the highest, and how many are above it.
void find(uint lane, uint need) {
    uint mine = 0u;
    for (uint j = 0u; j < BINS; j++) mine += bin[lane * BINS + j];
    sums[lane] = mine;
    barrier();
    uint src = 0u;
    for (uint d = 1u; d < LS; d *= 2u) {
        uint v = sums[src + lane];
        if (lane + d < LS) v += sums[src + lane + d];
        src ^= LS;
        sums[src + lane] = v;
        barrier();
    }
    uint total = sums[src + lane];
    uint above = total - mine;
    if (above < need && total >= need) {
        for (int j = int(BINS) - 1; j >= 0; j--) {
            uint c = bin[lane * BINS + uint(j)];
            if (above + c >= need) { g_digit = lane * BINS + uint(j); g_above = above; break; }
            above += c;
        }
    }
    barrier();
}

void clear_bins(uint lane) {
    for (uint j = 0u; j < BINS; j++) bin[lane * BINS + j] = 0u;
    barrier();
}

// Every score of the row once, 32 per lane at a time: `s` its position, `sk` its key.
#define EACH(n, what) \
    for (uint from = 0u; from < n; from += 32u * LS) { \
        vec4 v[8]; \
        for (uint k = 0u; k < 8u; k++) v[k] = SC.s[((r * SCS) >> 2u) + min((from >> 2u) + k * LS + lane, (n - 1u) >> 2u)]; \
        for (uint k = 0u; k < 8u; k++) for (uint c = 0u; c < 4u; c++) { \
            uint s = from + (k * LS + lane) * 4u + c; \
            if (s < n) { uint sk = skey(v[k][c]); what } \
        } \
    } \
    barrier();

// As in `attn-address`.
uint address(uint rt, uint s) {
    uint n = T.t[rt + 1u];
    if (s < n && s < SCS) {
        uint pe = PG + (T.t[rt] * MAXP + (s >> PSHIFT)) * 2u;
        return (T.t[pe] << 30u) | ((T.t[pe + 1u] + (s & (PAGE - 1u)) * KVW) >> 2u);
    }
    if (s >= n && s - n < T.t[rt + 2u] && s - n < RMAX) {
        uint slot = T.t[rt + 8u + s - n];
        return 0x80000000u | ((P1 + slot * P1S + AH * DA) >> 2u);
    }
    return 0u;
}

void put(uint r, uint at, uint s) {
    SEL.s[r * TOPK + at] = s;
    MAP.t[r * (TOPK + 1u) + 1u + at] = address(RT + r * 16u, s);
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint r = FIRST + gl_WorkGroupID.y;
    uint rt = RT + r * 16u;
    uint count = min(T.t[rt + 4u], uint(TOPK));
    if (lane == 0u) MAP.t[r * (TOPK + 1u)] = count;
    if (T.t[rt + 3u] == 0u) {
        for (uint j = lane; j < count; j += LS) MAP.t[r * (TOPK + 1u) + 1u + j] = address(rt, j);
        return;
    }
    uint n = min(T.t[rt + 5u], uint(SCS));
    // The bits 31..21 of the threshold: `idx-score` counted them.
    for (uint j = 0u; j < BINS; j++) bin[lane * BINS + j] = H.h[r * HS + lane * BINS + j];
    barrier();
    uint need = TOPK;
    find(lane, need);
    uint thr = g_digit;
    need -= g_above;
    barrier();
    clear_bins(lane);
    EACH(n, if ((sk >> 21u) == thr) atomicAdd(bin[(sk >> 10u) & 2047u], 1u);)
    find(lane, need);
    thr = (thr << 11u) | g_digit;
    need -= g_above;
    barrier();
    clear_bins(lane);
    EACH(n, if ((sk >> 10u) == thr) atomicAdd(bin[sk & 1023u], 1u);)
    find(lane, need);
    thr = (thr << 10u) | g_digit;
    uint ties = need - g_above;
    // A bit per position, then the place of each from the numbers in front of it.
    for (uint w = lane * WORDS; w < (lane + 1u) * WORDS; w++) { over[w] = 0u; same[w] = 0u; }
    barrier();
    EACH(n, if (sk > thr) atomicOr(over[s >> 5u], 1u << (s & 31u)); else if (sk == thr) atomicOr(same[s >> 5u], 1u << (s & 31u));)
    uint mine = 0u;
    for (uint w = lane * WORDS; w < (lane + 1u) * WORDS; w++) mine += uint(bitCount(over[w])) + (uint(bitCount(same[w])) << 16u);
    sums[lane] = mine;
    barrier();
    uint src = 0u;
    for (uint d = 1u; d < LS; d *= 2u) {
        uint v = sums[src + lane];
        if (lane >= d) v += sums[src + lane - d];
        src ^= LS;
        sums[src + lane] = v;
        barrier();
    }
    uint before = sums[src + lane] - mine;
    uint pg = before & 0xffffu;
    uint pt = before >> 16u;
    for (uint w = lane * WORDS; w < (lane + 1u) * WORDS; w++) {
        uint o = over[w];
        uint rest = o | same[w];
        while (rest != 0u) {
            uint b = uint(findLSB(rest));
            rest &= rest - 1u;
            if (((o >> b) & 1u) != 0u) {
                put(r, pg + min(pt, ties), w * 32u + b);
                pg++;
            } else {
                if (pt < ties) put(r, pg + pt, w * 32u + b);
                pt++;
            }
        }
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attn::AttnShape;
    use crate::kvstore::StorePrecision;

    fn layout(max_pages: u32) -> AttnLayout {
        AttnLayout {
            shape: AttnShape::NANO,
            page: 256,
            max_pages,
            stage: 4,
            store: StorePrecision::F32,
        }
    }

    #[test]
    fn only_contexts_a_workgroup_can_look_through() {
        assert!(fits(&layout(96)) && fits(&layout(128)));
        assert!(!fits(&layout(129)) && !fits(&layout(256)));
        let packed = AttnLayout {
            store: StorePrecision::F16,
            ..layout(96)
        };
        assert!(!fits(&packed));
    }

    #[test]
    fn the_rows_of_a_pass_do_not_change_the_kernel() {
        let (id, text) = source(&layout(96));
        let more = AttnLayout {
            stage: 8,
            ..layout(96)
        };
        assert_eq!(source(&more), (id.clone(), text.clone()));
        assert!(text.contains(&id));
        assert!(crate::requires::scan_glsl(&text).within(NEEDS));
        assert_eq!(
            crate::requires::scan_shared_bytes(&text),
            Some(NEEDS.shared_bytes)
        );
        if let Some(mut kernels) = crate::kernels::for_test("selection in one kernel") {
            kernels.compiler.spirv(&text).unwrap();
        }
    }
}
