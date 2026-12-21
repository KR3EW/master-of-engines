//! The convolution of the GDP input projections fused with the preparation
//! of keys and query: one pass over the key and query channels instead of
//! two.
//!
//! Separately, the convolution reads the raw projections and writes
//! `silu(conv)` over them, and the preparation
//! ([`super::gdpseq::GdpPackKey`]) reads the key and query channels again,
//! computes their norms and writes the normalised values in the lane-major
//! order of the sequential kernel. Both are bound by memory bandwidth on the
//! target device. The fused kernel does both with one read and one write
//! of every channel; the per-head scalars (`gamma`, `sigmoid(beta)`,
//! `silu(gate)`) stay with the preparation, which then reads and writes a
//! few hundred words per row ([`super::gdpseq::GdpPackKey::scalars`]).
//!
//! # Kernel
//!
//! One workgroup per head and block of [`FusePlan::block`] rows, with the
//! lanes and the reduction tree of the write kernel's norms. The rows before
//! a block come from the edge region the edge kernel of
//! [`super::gdpconv::ConvParKey`] fills beforehand (the block before may
//! already have overwritten them). Per row each lane convolves its key and
//! query columns (`lane + t * LS`, the columns of the norm's partial sums)
//! and its value channels, in the operations and order of the row kernel of
//! the convolution; then the norms follow in the operations and order of the
//! preparation, and the normalised values go to their packed places. The
//! windows of the snapshot rows and of the last row are written from the
//! registers.
//!
//! Push constants: those of the row-parallel convolution (p1 projection
//! base, p2 stride, p3 taps base, p4 source slot, p5 destination slot, p6
//! snapshot table, p7 window offset, p8 edge region, p11 rows). Bindings: 1
//! state pool, 3 work, 4 parameters.

use crate::error::{Error, Result};
use crate::kernelgen::{def, header};
use crate::mathfn;
use moe_twin::trunk::GdpShape;
use std::fmt::Write as _;

use super::gdpconv::ConvKernel;
use super::gdpseq::GdpSeqPlan;

/// Plan of the fused kernel. Changes no bit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FusePlan {
    /// Rows per workgroup (at least `K - 1`, at most 64).
    pub block: u32,
    /// Lanes per state row of the sequential kernel (fixes the packed
    /// order; must equal the plan's).
    pub lanes: u32,
}

impl FusePlan {
    /// Blocks of a chunk of `rows` rows.
    pub fn blocks(&self, rows: u32) -> u32 {
        rows.div_ceil(self.block.max(1)).max(1)
    }

    /// Words of the edge region for `rows` rows.
    pub fn edge_words(&self, shape: &GdpShape, rows: u32) -> u64 {
        u64::from(self.blocks(rows)) * u64::from(shape.taps - 1) * u64::from(shape.channels())
    }

    /// Checks the plan against a shape.
    pub fn check(&self, shape: &GdpShape) -> Result<()> {
        let ok = self.block >= shape.taps.saturating_sub(1).max(1)
            && self.block <= 64
            && matches!(self.lanes, 1 | 2 | 4)
            && shape.key_dim.is_multiple_of(4 * self.lanes)
            && shape.taps >= 2
            && shape.taps <= 8;
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "fused convolution: plan {self:?} does not fit the shape"
            )))
        }
    }

    /// Short name.
    pub fn name(&self) -> String {
        format!("b{}-l{}", self.block, self.lanes)
    }

    /// The plans the device run compares.
    pub fn candidates() -> Vec<FusePlan> {
        [4, 8, 16, 32]
            .into_iter()
            .map(|block| FusePlan { block, lanes: 4 })
            .collect()
    }
}

/// Whether a convolution kernel and a plan of the sequential kernel belong
/// together: the fused convolution with a plan that expects packed keys
/// (same lanes), every other convolution with a plan that does not.
pub fn paired(conv: ConvKernel, plan: GdpSeqPlan) -> bool {
    match conv {
        ConvKernel::Fused(f) => plan.packed && plan.prepacked && f.lanes == plan.lanes,
        _ => !plan.prepacked,
    }
}

/// The plan of the sequential kernel that goes with a fused convolution:
/// `plan` expecting packed keys, with the fusion's lanes.
pub fn prepacked(plan: GdpSeqPlan, fuse: FusePlan) -> GdpSeqPlan {
    GdpSeqPlan {
        lanes: fuse.lanes,
        packed: true,
        prepacked: true,
        ..plan
    }
}

/// The fused kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConvFuseKey {
    /// Shape.
    pub shape: GdpShape,
    /// Plan.
    pub plan: FusePlan,
}

impl ConvFuseKey {
    /// Unique text form: the cache key.
    pub fn id(&self) -> String {
        let s = &self.shape;
        format!(
            "pf-conv-fuse/h{}-k{}-v{}-j{}-t{}/{}",
            s.heads,
            s.key_dim,
            s.value_dim,
            s.steps,
            s.taps,
            self.plan.name()
        )
    }

    /// Lanes per workgroup: those of the write kernel's norms.
    pub fn local_size(&self) -> u32 {
        moe_twin::trunk::gdp_state_local_size(self.shape.value_dim)
    }

    /// Generates the GLSL source.
    pub fn glsl(&self) -> Result<String> {
        self.shape.check().map_err(|e| Error::Plan(e.to_string()))?;
        self.plan.check(&self.shape)?;
        let sh = &self.shape;
        let (h, dk, dv, nj) = (sh.heads, sh.key_dim, sh.value_dim, sh.steps);
        let mut s = header(self.local_size(), true, &self.id());
        def(&mut s, "NHEADS", h);
        def(&mut s, "DK", dk);
        def(&mut s, "DV", dv);
        def(&mut s, "NJ", nj);
        def(&mut s, "OFF_K", h * dk);
        def(&mut s, "OFF_V", h * dk * (1 + nj));
        def(&mut s, "CONV_CH", sh.channels());
        def(&mut s, "KTAPS", sh.taps);
        def(&mut s, "BLOCK", self.plan.block);
        def(&mut s, "LANES", self.plan.lanes);
        def(&mut s, "PER", 4 / self.plan.lanes);
        def(&mut s, "W", dk / self.plan.lanes);
        let _ = writeln!(
            s,
            "#define M_KEY_EPS uintBitsToFloat(0x{:08x}u)",
            moe_twin::trunk::GDP_KEY_EPS.to_bits()
        );
        let _ = writeln!(
            s,
            "#define M_INV_SQRT_DK uintBitsToFloat(0x{:08x}u)",
            (1.0 / (dk as f32).sqrt()).to_bits()
        );
        s.push_str(&mathfn::glsl());
        s.push_str(FUSE_BODY);
        Ok(s)
    }
}

/// The twin of the fused kernel over a convolution case: outputs of the
/// convolution channels (keys and query normalised and packed), final
/// window and snapshot windows.
pub fn twin(case: &super::gdpconv::ConvCase, lanes: u32) -> (Vec<f32>, Vec<f32>, Vec<Vec<f32>>) {
    let s = &case.shape;
    let c = s.channels() as usize;
    let stride = super::gdpconv::ConvCase::stride(s) as usize;
    let pr = s.proj_rows() as usize;
    let h = s.heads as usize;
    let p = moe_twin::trunk::GdpParams {
        read_factors: vec![],
        norm_gain: vec![],
        taps: vec![],
        neg_exp_a: vec![0.0; h],
        dt_bias: vec![0.0; h],
        out_gain: vec![],
        keep: vec![],
        write: vec![],
    };
    let mut window = case.window.clone();
    let mut out = Vec::with_capacity(case.rows as usize * c);
    let mut snaps = Vec::new();
    for n in 0..case.rows as usize {
        let row = &case.proj[n * stride..n * stride + pr];
        let mut o = moe_twin::trunk::conv_ref(s, &case.taps, row, &mut window);
        moe_twin::gdp_seq::pack_ref(s, lanes as usize, &p, &mut o);
        out.extend_from_slice(&o[..c]);
        if case.snapshots.contains(&(n as u32)) {
            snaps.push(window.clone());
        }
    }
    (out, window, snaps)
}

/// The fused kernel (see the module documentation).
const FUSE_BODY: &str = r#"
layout(std430, set = 0, binding = 1) buffer B1 { float s[]; } S;
layout(std430, set = 0, binding = 3) buffer B3 { float f[]; } F;
layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
#define PL ((DK + LS - 1u) / LS)
#define VC (NJ * DV)
#define VL ((VC + LS - 1u) / LS)
#define KM1 (KTAPS - 1u)
shared float sa[LS * (NJ + 1)];

// Lane-major position of column col (see the sequential kernel).
uint packpos(uint col) {
    uint c = col >> 2u;
    uint rem = col & 3u;
    return (rem / PER) * W + c * PER + (rem % PER);
}

// Base channel of vector j of head h (j < NJ: key j, j == NJ: query).
uint vbase(uint h, uint j) { return j < NJ ? OFF_K + (h * NJ + j) * DK : h * DK; }

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint h = gl_WorkGroupID.x;
    uint b = FIRST + gl_WorkGroupID.y + pc.p[15];
    uint rows = pc.p[11];
    uint n0 = b * BLOCK;
    if (n0 >= rows) return;
    uint eb = pc.p[8] + b * KM1 * CONV_CH;
    float hk[(NJ + 1u) * PL * KM1];
    float tk[(NJ + 1u) * PL * KTAPS];
    float hv[VL * KM1];
    float tv[VL * KTAPS];
    for (uint j = 0u; j <= NJ; j++) {
        for (uint t = 0u; t < PL; t++) {
            uint i = lane + t * LS;
            if (i < DK) {
                uint ch = vbase(h, j) + i;
                for (uint q = 0u; q < KM1; q++) hk[(j * PL + t) * KM1 + q] = F.f[eb + q * CONV_CH + ch];
                for (uint q = 0u; q < KTAPS; q++) tk[(j * PL + t) * KTAPS + q] = PF(pc.p[3] + ch * KTAPS + q);
            }
        }
    }
    for (uint u = 0u; u < VL; u++) {
        uint r = lane + u * LS;
        if (r < VC) {
            uint ch = OFF_V + h * VC + r;
            for (uint q = 0u; q < KM1; q++) hv[u * KM1 + q] = F.f[eb + q * CONV_CH + ch];
            for (uint q = 0u; q < KTAPS; q++) tv[u * KTAPS + q] = PF(pc.p[3] + ch * KTAPS + q);
        }
    }
    uint snaps = P.p[pc.p[6]];
    for (uint ii = 0u; ii < BLOCK; ii++) {
        uint n = n0 + ii;
        if (n >= rows) break;
        uint rb = pc.p[1] + n * pc.p[2];
        float keep[(NJ + 1u) * PL];
        for (uint j = 0u; j <= NJ; j++) {
            precise float a = 0.0;
            for (uint t = 0u; t < PL; t++) {
                uint i = lane + t * LS;
                float v = 0.0;
                if (i < DK) {
                    uint hb = (j * PL + t) * KM1;
                    uint tb = (j * PL + t) * KTAPS;
                    float raw = F.f[rb + vbase(h, j) + i];
                    PREC float sum = 0.0;
                    for (uint q = 0u; q < KM1; q++) {
                        PREC float tt = tk[tb + q] * hk[hb + q];
                        sum += tt;
                    }
                    PREC float tl = tk[tb + KM1] * raw;
                    sum += tl;
                    v = det_silu(sum);
                    for (uint q = 0u; q + 1u < KM1; q++) hk[hb + q] = hk[hb + q + 1u];
                    hk[hb + KM1 - 1u] = raw;
                    precise float sq = v * v;
                    a += sq;
                }
                keep[j * PL + t] = v;
            }
            sa[j * LS + lane] = a;
        }
        for (uint u = 0u; u < VL; u++) {
            uint r = lane + u * LS;
            if (r < VC) {
                uint ch = OFF_V + h * VC + r;
                float raw = F.f[rb + ch];
                PREC float sum = 0.0;
                for (uint q = 0u; q < KM1; q++) {
                    PREC float tt = tv[u * KTAPS + q] * hv[u * KM1 + q];
                    sum += tt;
                }
                PREC float tl = tv[u * KTAPS + KM1] * raw;
                sum += tl;
                F.f[rb + ch] = det_silu(sum);
                for (uint q = 0u; q + 1u < KM1; q++) hv[u * KM1 + q] = hv[u * KM1 + q + 1u];
                hv[u * KM1 + KM1 - 1u] = raw;
            }
        }
        barrier();
        for (uint s = LS >> 1u; s > 0u; s >>= 1u) {
            if (lane < s) {
                for (uint j = 0u; j <= NJ; j++) sa[j * LS + lane] += sa[j * LS + lane + s];
            }
            barrier();
        }
        float nk[NJ + 1u];
        for (uint j = 0u; j < NJ; j++) {
            precise float t = sa[j * LS] + M_KEY_EPS;
            nk[j] = det_rsqrt(t);
        }
        precise float tq = sa[NJ * LS] + M_KEY_EPS;
        precise float nq = det_rsqrt(tq) * M_INV_SQRT_DK;
        nk[NJ] = nq;
        for (uint j = 0u; j <= NJ; j++) {
            for (uint t = 0u; t < PL; t++) {
                uint i = lane + t * LS;
                if (i < DK) {
                    precise float v = keep[j * PL + t] * nk[j];
                    F.f[rb + vbase(h, j) + packpos(i)] = v;
                }
            }
        }
        // Windows after this row: snapshots and, after the last row, the
        // state's window.
        for (uint q = 0u; q <= snaps; q++) {
            uint sb;
            if (q < snaps) {
                if (P.p[pc.p[6] + 1u + 2u * q] != n) continue;
                sb = P.p[pc.p[6] + 2u + 2u * q] + pc.p[7];
            } else {
                if (n + 1u != rows) continue;
                sb = pc.p[5] + pc.p[7];
            }
            for (uint j = 0u; j <= NJ; j++) {
                for (uint t = 0u; t < PL; t++) {
                    uint i = lane + t * LS;
                    if (i < DK) {
                        uint ch = vbase(h, j) + i;
                        for (uint k = 0u; k < KM1; k++) S.s[sb + ch * KM1 + k] = hk[(j * PL + t) * KM1 + k];
                    }
                }
            }
            for (uint u = 0u; u < VL; u++) {
                uint r = lane + u * LS;
                if (r < VC) {
                    uint ch = OFF_V + h * VC + r;
                    for (uint k = 0u; k < KM1; k++) S.s[sb + ch * KM1 + k] = hv[u * KM1 + k];
                }
            }
        }
        barrier();
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_generate_and_pair() {
        let n = GdpShape::NANO;
        for plan in FusePlan::candidates() {
            let k = ConvFuseKey { shape: n, plan };
            assert!(k.glsl().unwrap().contains(&k.id()));
        }
        let bad = FusePlan { block: 2, lanes: 4 };
        assert!(bad.check(&n).is_err());
        let f = FusePlan {
            block: 16,
            lanes: 4,
        };
        let p = prepacked(GdpSeqPlan::DEFAULT, f);
        assert!(paired(ConvKernel::Fused(f), p));
        assert!(!paired(ConvKernel::Rows, p));
        assert!(!paired(ConvKernel::Fused(f), GdpSeqPlan::DEFAULT));
        assert!(paired(ConvKernel::Rows, GdpSeqPlan::DEFAULT));
    }

    #[test]
    fn sources_translate_when_a_compiler_is_present() {
        let mut c = crate::compile::Compiler::new(None);
        if !c.glslc_available() {
            eprintln!("SKIP sources_translate_when_a_compiler_is_present: no `glslc`");
            return;
        }
        for plan in FusePlan::candidates() {
            let k = ConvFuseKey {
                shape: GdpShape::NANO,
                plan,
            };
            if let Err(e) = c.spirv(&k.glsl().unwrap()) {
                panic!("{}: {e}", k.id());
            }
        }
    }
}
