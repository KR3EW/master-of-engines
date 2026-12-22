//! Bit-equal variants of two attention kernels of the prefill path, made
//! from their text (both faster on the target device):
//!
//! * [`select_scan`]: the radix rounds of the selection unchanged; the
//!   compaction of every block with subgroup prefix sums and one exchange of
//!   subgroup totals (2 barriers per block instead of 32). The selection is
//!   exact, so the positions and their order are the same.
//! * [`chunk_kloop`]: the query-key products with the loops swapped: each
//!   lane reads its key once and adds into one accumulator per head (per
//!   head the same products in the same order, so the same bits).

use crate::error::{Error, Result};

/// The compaction of the selection kernel of the prefill path, from its
/// comment to the end of the kernel (replaced by [`SELECT_SCAN_TAIL`]).
const SELECT_TAIL_MARK: &str = "    // prefix is the threshold key;";

/// The compaction with subgroup scans.
const SELECT_SCAN_TAIL: &str = r#"    // prefix is the threshold key; `want` ties at the threshold are taken,
    // the lowest positions first. Per block of LS positions: prefix sums of
    // "above" and "tie" within each subgroup, the subgroup totals through
    // workgroup memory; a lane's index is the takes before it.
    uint tie_run = 0u;
    uint sel_run = 0u;
    uint sgi = gl_SubgroupID;
    for (uint s0 = 0u; s0 < cnt; s0 += LS) {
        uint s = s0 + lane;
        uint k = s < cnt ? skey(SC.s[sb + s]) : 0u;
        uint gt = (s < cnt && k > prefix) ? 1u : 0u;
        uint eq = (s < cnt && k == prefix) ? 1u : 0u;
        uint gt_x = subgroupExclusiveAdd(gt);
        uint eq_x = subgroupExclusiveAdd(eq);
        uint gt_sg = subgroupAdd(gt);
        uint eq_sg = subgroupAdd(eq);
        if (subgroupElect()) {
            sg_gt[sgi] = gt_sg;
            sg_eq[sgi] = eq_sg;
        }
        barrier();
        uint gt_off = 0u;
        uint eq_off = 0u;
        uint gt_total = 0u;
        uint eq_total = 0u;
        for (uint i = 0u; i < gl_NumSubgroups; i++) {
            uint g = sg_gt[i];
            uint e = sg_eq[i];
            if (i < sgi) {
                gt_off += g;
                eq_off += e;
            }
            gt_total += g;
            eq_total += e;
        }
        uint room = want > tie_run ? want - tie_run : 0u;
        uint eq_before = eq_off + eq_x;
        uint take = gt | ((eq == 1u && eq_before < room) ? 1u : 0u);
        if (take == 1u) AWU.u[pc.p[10] + u * TOPK + sel_run + gt_off + gt_x + min(eq_before, room)] = s;
        sel_run += gt_total + min(eq_total, room);
        tie_run += eq_total;
        barrier();
    }
}
"#;

/// The selection kernel's text with the compaction by subgroup scans.
pub fn select_scan(base: &str) -> Result<String> {
    let at = base
        .find(SELECT_TAIL_MARK)
        .ok_or_else(|| Error::Plan("selection kernel: compaction not found".into()))?;
    let mut s = base[..at].to_string();
    s.push_str(SELECT_SCAN_TAIL);
    let s = s
        .replacen(
            "#version 450\n",
            "#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n#extension GL_KHR_shader_subgroup_arithmetic : require\n",
            1,
        )
        .replacen(
            "shared uint pick[2];",
            "shared uint pick[2];\nshared uint sg_gt[LS];\nshared uint sg_eq[LS];",
            1,
        );
    if !s.contains("sg_gt[LS]") {
        return Err(Error::Plan(
            "selection kernel: shared declarations not found".into(),
        ));
    }
    Ok(s)
}

/// The query-key products of the attention kernel of the prefill path, one
/// head after the other (each lane reads its key once per head).
const CHUNK_QK_OLD: &str = r#"    for (uint h = 0u; h < AH; h++) {
        float l = NEG_BIG;
        if (valid) {
            uint qb = (pc.p[3] + row * QKVS + h * DA) >> 2u;
            PREC vec4 t = vec4(0.0);
            for (uint c = 0u; c < DA / 4u; c++) {
                PREC vec4 p = AWV.v[qb + c] * MRV.v[kb + c];
                t += p;
            }"#;

/// The same products with the loops swapped: each lane reads its key once
/// and adds into one accumulator per head (per head the same products in
/// the same order, so the same bits).
const CHUNK_QK_NEW: &str = r#"    PREC vec4 tq[AH];
    for (uint h = 0u; h < AH; h++) tq[h] = vec4(0.0);
    if (valid) {
        uint qb0 = (pc.p[3] + row * QKVS) >> 2u;
        for (uint c = 0u; c < DA / 4u; c++) {
            vec4 kv = MRV.v[kb + c];
            for (uint h = 0u; h < AH; h++) {
                PREC vec4 p = AWV.v[qb0 + h * (DA / 4u) + c] * kv;
                tq[h] += p;
            }
        }
    }
    for (uint h = 0u; h < AH; h++) {
        float l = NEG_BIG;
        if (valid) {
            PREC vec4 t = tq[h];"#;

/// The attention kernel's text with the key read once per lane.
pub fn chunk_kloop(base: &str) -> Result<String> {
    if !base.contains(CHUNK_QK_OLD) {
        return Err(Error::Plan(
            "attention kernel: query-key loop not found".into(),
        ));
    }
    Ok(base.replacen(CHUNK_QK_OLD, CHUNK_QK_NEW, 1))
}

/// The attention kernel with its work groups in the order (tile of `t`
/// consecutive rows, block, row in the tile) instead of (row, block): the
/// rows of a tile read their `b`-th blocks of records one after the other,
/// and consecutive rows choose mostly the same positions, so the records
/// come from the cache. Every work group computes what it computed before
/// (the same bits); only the order in which they start changes.
pub fn chunk_tiled(base: &str, t: u32) -> Result<String> {
    const U: &str = "    uint u = UNIT;\n";
    const B: &str = "    uint b = gl_WorkGroupID.x;\n";
    if !base.contains(U) || !base.contains(B) {
        return Err(Error::Plan(
            "attention kernel: work group indices not found".into(),
        ));
    }
    let map = format!(
        "    uint nb_ = gl_NumWorkGroups.x;\n    uint ny_ = gl_NumWorkGroups.y;\n    uint flat_ = gl_WorkGroupID.y * nb_ + gl_WorkGroupID.x;\n    uint tile_ = flat_ / ({t}u * nb_);\n    uint base_ = tile_ * {t}u;\n    uint tr_ = min({t}u, ny_ - base_);\n    uint rem_ = flat_ - tile_ * {t}u * nb_;\n    uint bt_ = rem_ / tr_;\n    uint u = FIRST + base_ + (rem_ - bt_ * tr_) + pc.p[15];\n"
    );
    Ok(base
        .replacen(U, &map, 1)
        .replacen(B, "    uint b = bt_;\n", 1))
}
