//! The rounding class `DeviceF16` of the prefill path: dense and grouped
//! expert products with the device's cooperative matrix instructions (FP16
//! inputs, F32 accumulators), everything else as in the class `Exact`.
//!
//! # The class
//!
//! * Weights are decoded to `f32` exactly as in the first family (code times
//!   block scale, one rounding), then rounded to FP16 (nearest, ties to
//!   even). Activations are rounded to FP16 the same way.
//! * Each 16 x 16 x 16 step of the matrix instruction adds 16 products to an
//!   `f32` accumulator. The instruction is deterministic on the target
//!   device but follows no simple model of its rounding: a single product
//!   with a negative factor can be off by one bit at `2^(E_a + E_b - 23)`.
//!   The class is therefore checked against a bound (see [`check`]) instead
//!   of bit for bit, and the device must show that the instruction is
//!   deterministic ([`determinism`]) before the class may run.
//! * Tails (activation, stream write) are the first family's code on the
//!   `f32` result: the same deterministic functions.
//!
//! # Kernels
//!
//! The kernels are the second family's search kernels
//! ([`crate::pvariant::f16`]) with the bindings, the launch geometry and the
//! tails of the prefill path: binding 0 the control buffer, 1 weights, 2
//! inputs, 3 outputs and streams, 4 parameters, 5 route tables; dense: `x`
//! the activation tiles, units the matrix row tiles; experts: `x` the
//! matrix row tiles, units the tiles of the route table (one expert each).

#[path = "prefill_pair.rs"]
pub mod pair;
#[path = "prefill_f16_record.rs"]
pub mod record;
/// Expert tiles of few rows with the arithmetic of the write path.
#[path = "prefill_small.rs"]
pub mod small;

use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::arena::Arena;
use crate::device::{BufferId, Gpu, PC_WORDS, PipelineId};
use crate::error::{Error, Result};
use crate::kernelgen::WeightFormat;
use crate::kernels::Kernels;
use crate::prefill::kern::{PC_UNIT_OFFSET, PfEpilogue};
use crate::prefill::ops::{Cut, Live, PfCost, Piece, ProdSpec, work};
use crate::pvariant::f16::{self as pf16, ActSrc, F16Kind, F16Variant, WeightSrc};
use crate::seq::Stage;
use moe_twin::expert::ExpertShape;
use moe_twin::pvariant::ActSplit;

/// Rounding class of the prefill products.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum PrefillRounding {
    /// Bit for bit the write kernels' values (F32, their order of sums).
    #[default]
    Exact,
    /// FP16 inputs, F32 accumulators, the device's matrix instructions;
    /// checked against a bound, deterministic on the device.
    DeviceF16,
}

impl PrefillRounding {
    /// Name in reports (`exact`, `device-f16`).
    pub fn name(&self) -> &'static str {
        match self {
            PrefillRounding::Exact => "exact",
            PrefillRounding::DeviceF16 => "device-f16",
        }
    }

    /// The class of a name.
    pub fn from_name(name: &str) -> Option<PrefillRounding> {
        match name {
            "exact" => Some(PrefillRounding::Exact),
            "device-f16" | "f16" => Some(PrefillRounding::DeviceF16),
            _ => None,
        }
    }
}

/// The dense kernel: 64 x 64 tiles, eight subgroups of 32 lanes, K slabs of
/// 64, weights decoded in the kernel, activations converted while staging.
pub const DENSE: F16Variant = F16Variant {
    name: "pf16-dense-t64x64-sg8",
    subgroup: 32,
    sg_m: 2,
    sg_n: 4,
    frag_m: 2,
    frag_n: 1,
    k_depth: 64,
    group: 8,
    bufs: 1,
    prefetch: true,
    frag_ahead: false,
    wsrc: WeightSrc::Packed,
    asrc: ActSrc::F32,
    split: ActSplit::Single,
    tiles_inner: false,
    rest16: false,
    fastdec: false,
};

/// The grouped expert kernel (up and down): 64 matrix rows x 32 route rows,
/// eight subgroups, MXFP4 decoded on the bits.
pub const EXPERT: F16Variant = F16Variant {
    name: "pf16-expert-t64x32-sg8-fd",
    subgroup: 32,
    sg_m: 4,
    sg_n: 2,
    frag_m: 1,
    frag_n: 1,
    k_depth: 64,
    group: 1,
    bufs: 1,
    prefetch: true,
    frag_ahead: false,
    wsrc: WeightSrc::Packed,
    asrc: ActSrc::F32,
    split: ActSplit::Single,
    tiles_inner: false,
    rest16: false,
    fastdec: true,
};

/// The grouped expert kernel with route tiles of 64 rows (for larger
/// chunks: one weight decode serves twice the rows).
pub const EXPERT64: F16Variant = F16Variant {
    name: "pf16-expert-t64x64-sg8-fd",
    sg_m: 2,
    sg_n: 4,
    frag_m: 2,
    frag_n: 1,
    ..EXPERT
};

/// The dense kernel reading weights the path converted to FP16 before
/// ([`cvt_glsl`]); the same values as [`DENSE`] (both round the decoded
/// `f32` weight to FP16 once), without the decode in the product.
pub const DENSE_WH: F16Variant = F16Variant {
    name: "pf16-dense-t64x64-sg8-wh",
    wsrc: WeightSrc::Half,
    ..DENSE
};

/// [`DENSE_WH`] reading FP16 activations (converted once before the
/// product); the same values (the kernel rounds `f32` activations to FP16
/// while staging otherwise).
pub const DENSE_WHX: F16Variant = F16Variant {
    name: "pf16-dense-t64x64-sg8-whx",
    asrc: ActSrc::Half,
    ..DENSE_WH
};

/// [`DENSE_WHX`] with tiles of 128 x 128 (four weight and two token
/// fragments per subgroup): faster on the trunk and GDP forms of Mistral 5
/// Nano on the target device, the same bits. For matrices of 4,096 rows
/// and more.
pub const DENSE_WHX128: F16Variant = F16Variant {
    name: "pf16-dense-t128x128-sg8-whx",
    frag_m: 4,
    frag_n: 2,
    ..DENSE_WHX
};

/// The grouped expert kernel with route tiles of 128 rows (two token
/// fragments per subgroup): for chunks of 8,192 rows and more.
pub const EXPERT128: F16Variant = F16Variant {
    name: "pf16-expert-t64x128-sg8-fd",
    sg_m: 2,
    sg_n: 4,
    frag_m: 2,
    frag_n: 2,
    ..EXPERT
};

/// Bytes of the FP16 activation scratch of the path per row of a chunk
/// (inputs up to 16,384 wide).
pub const X_SCRATCH_BYTES_PER_ROW: u64 = 16384 * 2;

// The resident direct path is shape-checked; its widest input is FFN W2.
pub(crate) fn activation_bytes(compact: bool) -> u64 {
    if compact {
        12288 * 2
    } else {
        X_SCRATCH_BYTES_PER_ROW
    }
}

/// Bytes of the FP16 weight scratch of the path (the largest dense matrix
/// of Mistral 5 Nano: 18,528 x 3,072 halves = 114 MB); larger matrices use
/// [`DENSE`].
pub const DENSE_SCRATCH_BYTES: u64 = 128 << 20;

/// Identifier and GLSL of the weight conversion of the path: rows of a
/// packed matrix (binding 1 from word p2, p1 rows) to FP16 rows (binding 3
/// from half p6), one lane per row and block of 32 columns.
pub fn cvt_glsl(format: WeightFormat, cols: u32) -> Result<(String, String)> {
    let search = pf16::cvt_w_glsl(format, cols)?;
    let id = format!("pf16/cvt-w-{}-c{cols}", format.name());
    let mut s = replace_once(
        &search,
        "layout(std430, set = 0, binding = 0) buffer B0 { float s[]; } SCR;",
        "layout(std430, set = 0, binding = 0) readonly buffer B0 { uint c[]; } CTL;",
        "binding 0",
    )?;
    s = replace_once(
        &s,
        "layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } T;",
        "",
        "binding 4",
    )?;
    Ok((
        id.clone(),
        s.replacen(
            "// generated kernel: ",
            &format!("// generated kernel: {id} from "),
            1,
        ),
    ))
}

/// Identifier and GLSL of the activation conversion of the path: `p1`
/// groups of eight `f32` (binding 2 from element `p4`) to FP16 (binding 3
/// from half `p6`).
pub fn cvtx_glsl() -> Result<(String, String)> {
    let search = pf16::cvt_x_glsl();
    let id = "pf16/cvt-x".to_string();
    let mut s = replace_once(
        &search,
        "layout(std430, set = 0, binding = 0) buffer B0 { float s[]; } SCR;",
        "layout(std430, set = 0, binding = 0) readonly buffer B0 { uint c[]; } CTL;",
        "binding 0",
    )?;
    s = replace_once(
        &s,
        "layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } T;",
        "",
        "binding 4",
    )?;
    Ok((
        id.clone(),
        s.replacen(
            "// generated kernel: ",
            &format!("// generated kernel: {id} from "),
            1,
        ),
    ))
}

/// Token tiles per band of the dense kernel ([`DENSE`]: 8 x 64 rows, 6 MB of
/// `f32` activations at 3,072 columns).
pub const DENSE_BAND: u32 = 8;

/// Estimated speed of the class against the first family's cost model
/// (cautious: an underestimate makes submissions too long).
pub const DENSE_SPEEDUP: f64 = 4.0;
/// The same for the grouped expert products.
pub const EXPERT_SPEEDUP: f64 = 2.0;

const PROD_BINDINGS: &str = r#"layout(std430, set = 0, binding = 0) readonly buffer B0 { uint c[]; } CTL;
#define SLOT (pc.p[0] * 8u)
#define FIRST CTL.c[SLOT + 3u]
#define COUNT CTL.c[SLOT + 4u]
#define LIVE CTL.c[SLOT + 5u]"#;

const PROD_TAIL_BINDINGS: &str = r#"layout(std430, set = 0, binding = 4) readonly buffer B4 { uint p[]; } P;
#define PF(i) uintBitsToFloat(P.p[i])
layout(std430, set = 0, binding = 5) readonly buffer B5 { uint t[]; } T;
shared float scr_s[SGS * 256];"#;

/// Workgroups walk the grid in bands of `BAND` token tiles: within a band
/// the token tiles of one weight tile follow each other, and the band's
/// activations stay in the cache while every weight tile of the dispatch
/// passes once. (Token tiles fastest over the whole grid streams all
/// activations once per weight tile: from 4,096 rows on they no longer fit
/// the cache.)
const DENSE_PROLOGUE: &str = r#"    uint nx_ = gl_NumWorkGroups.x;
    uint ny_ = gl_NumWorkGroups.y;
    uint g_ = gl_WorkGroupID.y * nx_ + gl_WorkGroupID.x;
    uint band_ = g_ / (BAND * ny_);
    uint inb_ = g_ - band_ * BAND * ny_;
    uint gsz_ = min(BAND, nx_ - band_ * BAND);
    uint unit = FIRST + inb_ / gsz_ + pc.p[15];
    uint r0 = unit * TM;
    uint n0 = (band_ * BAND + inb_ % gsz_) * TN;
    uint live = LIVE;
    if (n0 >= live) return;
    uint nrows = min(TN, live - n0);
    uint mrows = pc.p[1];
    uint wbase = pc.p[2];
"#;

/// The tail: every fragment through this subgroup's slot of workgroup
/// memory (dense, for the per-element tails) or straight to memory (whole
/// expert fragments).
const EPILOGUE: &str = r#"    // Epilogue.
    uint slot = sgid * 256u;
    [[unroll]] for (uint i = 0u; i < FN; i++) {
        [[unroll]] for (uint j = 0u; j < FM; j++) {
            CM_C c = acc[i * FM + j];
#if SPLIT == 1
            c = c + accl[i * FM + j] * SPLIT_INV;
#endif
            uint tok = (sgn * FN + i) * 16u;
            uint row = r0 + (sgm * FM + j) * 16u;
#if MODE == 0
#if EPI == 0 && DIRECT_STORE == 1
            if (tok + 16u <= nrows && row + 16u <= mrows) {
                // Whole fragment of a plain product: straight to memory.
                coopMatStore(c, Y.f, pc.p[6] + (n0 + tok) * pc.p[7] + pc.p[8] + row, pc.p[7], gl_CooperativeMatrixLayoutRowMajor);
            } else
#endif
            if (tok < nrows && row < mrows) {
                coopMatStore(c, scr_s, slot, 16u, gl_CooperativeMatrixLayoutRowMajor);
                subgroupMemoryBarrierShared();
                subgroupBarrier();
                for (uint e_ = lane; e_ < 256u; e_ += SG) {
                    uint n = tok + e_ / 16u;
                    uint grow = row + e_ % 16u;
                    if (n < nrows && grow < mrows) {
                        float v = scr_s[slot + e_];
                        uint xrow_ = n0 + n;
                        uint gr = pc.p[8] + grow;
#if EPI == 0
                        Y.f[pc.p[6] + xrow_ * pc.p[7] + gr] = v;
#elif EPI == 2
                        Y.f[pc.p[6] + xrow_ * pc.p[7] + gr] = det_act(v);
#elif EPI == 3 || EPI == 4
#if EPI == 4
                        PREC float u = v + Y.f[pc.p[12] + xrow_ * pc.p[13] + gr];
#else
                        float u = v;
#endif
                        uint xs0 = pc.p[10] + xrow_ * pc.p[11] + gr;
                        for (uint s_ = 0u; s_ < NSTREAMS; s_++) {
                            PREC float kx = PF(pc.p[9] + s_) * Y.f[xs0 + s_ * DMODEL];
                            PREC float gu = PF(pc.p[9] + NSTREAMS + s_) * u;
                            PREC float nx = kx + gu;
                            Y.f[xs0 + s_ * DMODEL] = nx;
                        }
#if STORE_UPDATE == 1
                        Y.f[pc.p[6] + xrow_ * pc.p[7] + gr] = u;
#endif
#endif
                    }
                }
                subgroupMemoryBarrierShared();
                subgroupBarrier();
            }
#else
#if MODE == 1
            for (int q = 0; q < c.length(); q++) c[q] = det_act(c[q]);
#endif
            uint ob = pc.p[6] + (p0 + tok) * MROWS + row;
            if (tok + 16u <= nrows && row + 16u <= mrows) {
                coopMatStore(c, Y.f, ob, MROWS, gl_CooperativeMatrixLayoutRowMajor);
            } else if (tok < nrows && row < mrows) {
                coopMatStore(c, scr_s, slot, 16u, gl_CooperativeMatrixLayoutRowMajor);
                subgroupMemoryBarrierShared();
                subgroupBarrier();
                for (uint e_ = lane; e_ < 256u; e_ += SG) {
                    uint t_ = e_ / 16u;
                    uint r_ = e_ % 16u;
                    if (tok + t_ < nrows && row + r_ < mrows) Y.f[ob + t_ * MROWS + r_] = scr_s[slot + e_];
                }
                subgroupMemoryBarrierShared();
                subgroupBarrier();
            }
#endif
        }
    }
}
"#;

fn epi_name(e: &PfEpilogue) -> String {
    match e {
        PfEpilogue::Store => "store".into(),
        PfEpilogue::StoreHalf { rows } => format!("store-half{rows}"),
        PfEpilogue::Act { clamp_bits } => format!("act-{clamp_bits:08x}"),
        PfEpilogue::Write {
            streams,
            d,
            store_update,
        } => format!("write-s{streams}-d{d}-u{}", u8::from(*store_update)),
        PfEpilogue::WriteAdd {
            streams,
            d,
            store_update,
        } => format!("writeadd-s{streams}-d{d}-u{}", u8::from(*store_update)),
    }
}

fn epi_defs(e: &PfEpilogue) -> Result<String> {
    let mut s = String::new();
    match *e {
        PfEpilogue::Store | PfEpilogue::StoreHalf { .. } => s.push_str("#define EPI 0\n"),
        PfEpilogue::Act { clamp_bits } => {
            let c = f32::from_bits(clamp_bits);
            if !(c.is_finite() && c > 0.0) {
                return Err(Error::Plan("activation clamp must be positive".into()));
            }
            let _ = writeln!(
                s,
                "#define EPI 2\n#define M_CLAMP uintBitsToFloat(0x{:08x}u)\n#define M_INV_CLAMP uintBitsToFloat(0x{:08x}u)",
                c.to_bits(),
                (1.0 / c).to_bits()
            );
        }
        PfEpilogue::Write {
            streams,
            d,
            store_update,
        }
        | PfEpilogue::WriteAdd {
            streams,
            d,
            store_update,
        } => {
            if !(1..=8).contains(&streams) || d == 0 {
                return Err(Error::Plan("write: streams in 1..=8".into()));
            }
            let add = matches!(e, PfEpilogue::WriteAdd { .. });
            let _ = writeln!(
                s,
                "#define EPI {}\n#define NSTREAMS {streams}\n#define DMODEL {d}\n#define STORE_UPDATE {}",
                if add { 4 } else { 3 },
                u32::from(store_update)
            );
        }
    }
    Ok(s)
}

fn replace_once(s: &str, from: &str, to: &str, what: &str) -> Result<String> {
    if !s.contains(from) {
        return Err(Error::Plan(format!("f16 prefill kernel: {what} not found")));
    }
    Ok(s.replacen(from, to, 1))
}

/// Turns a search kernel into a kernel of the prefill path.
fn to_path(search: &str, extra_defs: &str, dense: bool) -> Result<String> {
    let mut s = replace_once(
        search,
        "layout(std430, set = 0, binding = 0) buffer B0 { float s[]; } SCR;",
        &format!("{extra_defs}{PROD_BINDINGS}"),
        "binding 0",
    )?;
    s = replace_once(
        &s,
        "layout(std430, set = 0, binding = 4) readonly buffer B4 { uint t[]; } T;",
        PROD_TAIL_BINDINGS,
        "binding 4",
    )?;
    if dense {
        let a = s
            .find("    uint parts = pc.p[14];")
            .ok_or_else(|| Error::Plan("f16 prefill kernel: dense prologue not found".into()))?;
        let end_mark = "    uint wbase = pc.p[2];\n#else";
        let b = s[a..].find(end_mark).ok_or_else(|| {
            Error::Plan("f16 prefill kernel: dense prologue end not found".into())
        })? + a;
        s = format!(
            "{}{}#else{}",
            &s[..a],
            DENSE_PROLOGUE,
            &s[b + end_mark.len()..]
        );
    } else {
        s = replace_once(
            &s,
            "    uint tb = pc.p[9] + (tix + pc.p[15]) * 4u;",
            "    uint tb = pc.p[9] + (FIRST + tix + pc.p[15]) * 4u;",
            "tile index",
        )?;
    }
    let e = s
        .find("    // Epilogue: whole fragments")
        .ok_or_else(|| Error::Plan("f16 prefill kernel: epilogue not found".into()))?;
    s.truncate(e);
    s.push_str(EPILOGUE);
    if s.contains("SCR.") {
        return Err(Error::Plan(
            "f16 prefill kernel: scratch binding left".into(),
        ));
    }
    Ok(s)
}

/// Identifier and GLSL of the dense kernel for a matrix format, a column
/// count and a tail.
pub fn dense_glsl(
    v: &F16Variant,
    format: WeightFormat,
    cols: u32,
    epilogue: &PfEpilogue,
) -> Result<(String, String)> {
    dense_glsl_opts(v, format, cols, epilogue, true)
}

/// [`dense_glsl`] with the choice of the tail of a plain product: whole
/// fragments straight to memory (`direct`, the path's choice) or every
/// fragment through workgroup memory (the first form, for comparison).
pub fn dense_glsl_opts(
    v: &F16Variant,
    format: WeightFormat,
    cols: u32,
    epilogue: &PfEpilogue,
    direct: bool,
) -> Result<(String, String)> {
    if let PfEpilogue::StoreHalf { rows } = *epilogue {
        let plain = dense_glsl_opts(v, format, cols, &PfEpilogue::Store, direct)?;
        return super::half::product(plain, rows);
    }
    let kind = F16Kind::Dense { format, cols };
    let search = pf16::glsl(v, &kind)?;
    let id = format!(
        "pf16/{}/{}{}",
        pf16::id(v, &kind),
        epi_name(epilogue),
        if direct { "" } else { "/staged" }
    );
    let g = to_path(
        &search,
        &format!(
            "#define BAND {DENSE_BAND}u\n#define DIRECT_STORE {}\n{}",
            u32::from(direct),
            epi_defs(epilogue)?
        ),
        true,
    )?;
    Ok((
        id.clone(),
        g.replacen(
            "// generated kernel: ",
            &format!("// generated kernel: {id} from "),
            1,
        ),
    ))
}

/// Identifier and GLSL of a grouped expert kernel (`up`: the
/// up-projection with the activation tail; else the down-projection).
pub fn expert_glsl(v: &F16Variant, shape: &ExpertShape, up: bool) -> Result<(String, String)> {
    let kind = if up {
        F16Kind::Up { shape: *shape }
    } else {
        F16Kind::Down { shape: *shape }
    };
    let search = pf16::glsl(v, &kind)?;
    let id = format!("pf16/{}", pf16::id(v, &kind));
    let g = to_path(&search, "", false)?;
    Ok((
        id.clone(),
        g.replacen(
            "// generated kernel: ",
            &format!("// generated kernel: {id} from "),
            1,
        ),
    ))
}

/// A stage label without its layer number, part number and row range (for
/// the fine profile: `layers.12 experts up part 3` -> `experts up part`).
pub fn label_stem(label: &str) -> String {
    let mut out = Vec::new();
    for w in label.split_whitespace() {
        if w.starts_with("layers.") || w.chars().all(|c| c.is_ascii_digit() || c == '.') {
            continue;
        }
        out.push(w);
    }
    let s = out.join(" ");
    match s.find(" rows") {
        Some(i) => s[..i].to_string(),
        None => s,
    }
}

static COMPILE_ONLY: AtomicBool = AtomicBool::new(false);
static DENSE128_FROM: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(4096);

type DenseWork = std::collections::BTreeMap<
    String,
    (u32, u32, &'static str, std::collections::BTreeSet<String>),
>;
static DENSE_WORK: std::sync::Mutex<DenseWork> = std::sync::Mutex::new(DenseWork::new());

/// Clear process-wide reporting between serial benchmark cases.
pub fn reset_dense_work_report() {
    DENSE_WORK.lock().unwrap_or_else(|e| e.into_inner()).clear();
}

/// The dense products of the class that were planned in this process, by
/// label stem ([`label_stem`]): matrix rows and columns, the kernel, and
/// the number of distinct matrices (products of the model with this stem).
/// One activation row through one product is `2 * rows * cols` floating
/// point operations: with the fine profile this gives the rate of every
/// product inside a whole pass.
pub fn dense_work_report() -> serde_json::Value {
    let map = DENSE_WORK.lock().unwrap_or_else(|e| e.into_inner());
    serde_json::Value::Object(
        map.iter()
            .map(|(stem, (rows, cols, kernel, labels))| {
                (
                    stem.clone(),
                    serde_json::json!({
                        "rows": rows, "cols": cols, "kernel": kernel, "products": labels.len(),
                        "flops_per_row": 2.0 * f64::from(*rows) * f64::from(*cols) * labels.len() as f64,
                    }),
                )
            })
            .collect(),
    )
}

/// Sets the number of matrix rows from which the dense products of the
/// class use the kernel with tiles of 128 x 128 ([`DENSE_WHX128`]) instead
/// of 64 x 64 ([`DENSE_WHX`]); both give the same values. Process-wide, for
/// measurements; the built-in value is 4096.
pub fn set_dense128_from(rows: u32) {
    DENSE128_FROM.store(rows.max(128), Ordering::Relaxed);
}

/// The value of [`set_dense128_from`].
pub fn dense128_from() -> u32 {
    DENSE128_FROM.load(Ordering::Relaxed)
}

/// With `true`, [`pipeline`] translates and caches the kernels of the class
/// but hands out a kernel that does nothing (for filling a kernel cache on
/// a machine without cooperative matrices; such a run computes nothing
/// useful and must not be measured).
pub fn set_compile_only(on: bool) {
    COMPILE_ONLY.store(on, Ordering::SeqCst);
}

/// Whether [`set_compile_only`] is on.
pub fn compile_only() -> bool {
    COMPILE_ONLY.load(Ordering::SeqCst)
}

const PLACEHOLDER: &str = r#"#version 450
// generated kernel: pf16/placeholder
layout(local_size_x = 32) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
void main() {}
"#;

/// SPIR-V of a kernel of the class (Vulkan 1.3), through the kernel cache
/// directory of `kernels` (a cached module is used without a compiler).
pub fn spirv(kernels: &Kernels, glsl: &str) -> Result<Vec<u32>> {
    let even = kernels.compiler.matrix_source(glsl)?;
    let glsl = even.as_deref().unwrap_or(glsl);
    let dir = kernels.compiler.cache_dir().map(|d| d.to_path_buf());
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in "moe-vk-coop-spv-1".bytes().chain([0u8]).chain(glsl.bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    if let Some(words) = kernels.compiler.record(h, true, glsl) {
        return Ok(words);
    }
    if let Some(result) = kernels.compiler.pinned(h, true) {
        return result;
    }
    let file = dir.as_ref().map(|d| d.join(format!("{h:016x}.coop.spv")));
    if let Some(f) = &file
        && let Ok(bytes) = std::fs::read(f)
        && bytes.len() >= 20
        && bytes.len().is_multiple_of(4)
    {
        let words: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        if words[0] == 0x0723_0203 {
            return Ok(words);
        }
    }
    let words = crate::prefill::coop::translate(glsl)?;
    if let Some(f) = &file {
        if let Some(d) = f.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let tmp = f.with_extension("tmp");
        if std::fs::write(&tmp, bytes).is_ok() {
            let _ = std::fs::rename(&tmp, f);
        }
    }
    Ok(words)
}

/// Pipeline of a kernel of the class. The device must have been opened with
/// cooperative matrices ([`crate::DeviceConfig::cooperative`]); otherwise an
/// error (no silent fallback), except in [`compile_only`] mode.
pub fn pipeline(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    id: &str,
    glsl: &str,
    subgroup: u32,
) -> Result<PipelineId> {
    // The same kernel with even row distances is another one, and pipelines are kept by name.
    let even = kernels.compiler.matrix_source(glsl)?;
    let id = &*match &even {
        Some(_) => format!("{id}{}", crate::even_rows::MARK),
        None => id.to_owned(),
    };
    if !compile_only()
        && let Some(p) = gpu.known_pipeline(id)
    {
        return Ok(p);
    }
    let words = spirv(kernels, glsl)?;
    if compile_only() {
        let p = kernels.compiler.spirv(PLACEHOLDER)?;
        return gpu.pipeline("pf16/placeholder", &p);
    }
    if !gpu.config().cooperative {
        return Err(Error::Missing(
            "the rounding class device-f16 needs a device opened with cooperative matrices".into(),
        ));
    }
    // The kernels that only convert values name the extension too, but hold no matrix.
    if glsl.contains("coopmat<") {
        // Made for this number of lanes: any other gives wrong values, not an error.
        gpu.check_matrix_instruction(subgroup)?;
    }
    match gpu.subgroup_size_range() {
        Some((lo, hi)) if (lo..=hi).contains(&subgroup) => {
            gpu.pipeline_with_subgroup_size(id, &words, subgroup)
        }
        _ => gpu.pipeline(id, &words),
    }
}

/// [`pipeline`] of the kernel `source` writes, which is asked only once per `parts`
/// ([`Kernels::made`]): everything the source depends on.
pub(crate) fn made(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    parts: std::fmt::Arguments<'_>,
    subgroup: u32,
    source: impl FnOnce() -> Result<(String, String)>,
) -> Result<PipelineId> {
    let only = compile_only();
    kernels.made(
        gpu,
        format_args!("pf16 {parts} wave {subgroup} {only}"),
        |gpu, kernels| {
            let (id, glsl) = source()?;
            pipeline(gpu, kernels, &id, &glsl, subgroup)
        },
    )
}

/// Inputs, outputs and tail parameters of a dense product dispatch.
#[derive(Debug, Clone, Copy)]
pub struct DenseIo {
    /// Buffer of the inputs (binding 2).
    pub x: BufferId,
    /// Word offset of the inputs.
    pub x_base: u32,
    /// Input stride per row.
    pub x_stride: u32,
    /// Buffer of the outputs and streams (binding 3).
    pub y: BufferId,
    /// Word offset of the outputs.
    pub y_base: u32,
    /// Output stride per row.
    pub y_stride: u32,
    /// Push constants 9 to 13 (tail).
    pub epi_pc: [u32; 5],
    /// Parameter buffer (binding 4).
    pub params: BufferId,
    /// Largest number of rows of a chunk.
    pub max_rows: u32,
}

impl DenseIo {
    /// The inputs and outputs of a product of the prefill path.
    pub fn of(spec: &ProdSpec) -> DenseIo {
        DenseIo {
            x: spec.x,
            x_base: spec.x_base,
            x_stride: spec.x_stride,
            y: spec.y,
            y_base: spec.y_base,
            y_stride: spec.y_stride,
            epi_pc: spec.epi_pc,
            params: spec.params,
            max_rows: spec.max_rows,
        }
    }
}

/// One dense product dispatch over `seg_rows` matrix rows from word
/// `w_word` of `w` (global rows from `first_row`).
#[allow(clippy::too_many_arguments)]
pub fn dense_stage(
    label: String,
    pipe: PipelineId,
    v: &F16Variant,
    w: BufferId,
    w_word: u32,
    seg_rows: u32,
    first_row: u32,
    cols: u32,
    cost: &PfCost,
    io: &DenseIo,
    barrier_before: bool,
) -> Stage {
    let units = seg_rows.div_ceil(v.tm());
    let mut pc = [0u32; PC_WORDS];
    pc[1] = seg_rows;
    pc[2] = w_word;
    pc[4] = io.x_base;
    pc[5] = io.x_stride;
    pc[6] = io.y_base;
    pc[7] = io.y_stride;
    pc[8] = first_row;
    pc[9..14].copy_from_slice(&io.epi_pc);
    pc[PC_UNIT_OFFSET] = 0;
    let flops_unit = 2.0 * f64::from(v.tm()) * f64::from(cols) * f64::from(io.max_rows);
    work(
        label,
        pipe,
        [w, io.x, io.y, io.params, io.params],
        pc,
        io.max_rows.div_ceil(v.tn()),
        units,
        cost.flops(flops_unit) / DENSE_SPEEDUP,
        barrier_before,
    )
}

/// The dense product of the prefill path in the class `DeviceF16`. With a
/// scratch buffer (`Some((buffer, bytes))`) large enough for the matrix:
/// one conversion stage per arena segment into the scratch, then the
/// product of [`DENSE_WH`] over all rows. Otherwise one stage of [`DENSE`]
/// per arena segment. Both give the same values.
#[allow(clippy::too_many_arguments)]
pub fn prod_pieces(
    resident_weight: Option<BufferId>,
    mode: Option<&str>,
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    arena: &Arena,
    cost: &PfCost,
    spec: &ProdSpec,
    scratch: Option<(BufferId, u64)>,
    xscratch: Option<(BufferId, u64)>,
) -> Result<Vec<Piece>> {
    det::ensure_deterministic(gpu, kernels)?;
    let m = spec.matrix;
    let p = arena.plan().placement(m.placement)?;
    let row_bytes = u64::from(m.format.row_words(m.cols)) * 4;
    if p.unit_bytes != row_bytes || p.units != u64::from(m.rows) {
        return Err(Error::Range(format!(
            "{}: placement `{}` does not hold the matrix",
            spec.label, p.name
        )));
    }
    if !spec.x_base.is_multiple_of(4) || !spec.x_stride.is_multiple_of(4) || spec.x_stride < m.cols
    {
        return Err(Error::Range(format!(
            "{}: input base and stride must be multiples of 4",
            spec.label
        )));
    }
    let io = DenseIo::of(spec);
    let mut out = Vec::new();
    let half_bytes = u64::from(m.rows) * u64::from(m.cols) * 2;
    if let Some((sb, bytes)) = scratch.or_else(|| resident_weight.map(|b| (b, half_bytes)))
        && half_bytes <= bytes
        && m.cols.is_multiple_of(32)
    {
        let panel = pdense::select(mode, &spec.label, m.rows, m.cols);
        if resident_weight.is_none() {
            let strips = panel == Some(pdense::PANEL);
            let parts = format_args!("weight {strips} {:?} {}", m.format, m.cols);
            let cpipe = made(gpu, kernels, parts, 0, || {
                if strips {
                    pdense::weight(m.format, m.cols)
                } else {
                    cvt_glsl(m.format, m.cols)
                }
            })?;
            for (i, seg) in p.segments.iter().enumerate() {
                let lanes = seg.units as u32 * (m.cols / 32);
                let mut pc = [0u32; PC_WORDS];
                pc[1] = seg.units as u32;
                pc[2] = (seg.offset / 4) as u32;
                pc[6] = seg.first_unit as u32 * m.cols;
                if panel == Some(pdense::PANEL) {
                    pc[7] = m.rows;
                }
                let stage = work(
                    format!("{} rows {}.. f16 convert", spec.label, seg.first_unit),
                    cpipe,
                    [arena.buffer(seg.chunk), sb, sb, spec.params, spec.params],
                    pc,
                    lanes.div_ceil(256),
                    1,
                    cost.bytes(seg.units as f64 * (row_bytes as f64 + 2.0 * f64::from(m.cols))),
                    i == 0,
                );
                out.push(Piece {
                    stage,
                    cut: Cut::Units,
                    live: Live::Fixed(1),
                    row_seconds: 0.0,
                    weight_bytes: seg.units * row_bytes,
                    macs_per_row: 0,
                });
            }
        }
        let sb = resident_weight.unwrap_or(sb);
        // The activations as FP16 once (the same rounding the kernel does
        // while staging), when the scratch holds the rows.
        let x_halves = u64::from(spec.max_rows) * u64::from(spec.x_stride);
        let (v, io) = match xscratch {
            Some((xb, xbytes))
                if x_halves * 2 <= xbytes
                    && spec.x_stride.is_multiple_of(8)
                    && spec.x_base.is_multiple_of(8) =>
            {
                let live = panel.is_some();
                let xpipe = made(gpu, kernels, format_args!("x {live}"), 0, || {
                    if live { pdense::live_x() } else { cvtx_glsl() }
                })?;
                let n8 = if panel.is_some() {
                    spec.max_rows * (m.cols / 8)
                } else {
                    (x_halves / 8) as u32
                };
                let mut pc = [0u32; PC_WORDS];
                pc[1] = n8;
                pc[4] = spec.x_base;
                if panel.is_some() {
                    pc[5] = spec.x_stride / 8;
                    pc[7] = m.cols / 8;
                }
                pc[6] = 0;
                let stage = work(
                    format!("{} f16 convert x", spec.label),
                    xpipe,
                    [spec.x, spec.x, xb, spec.params, spec.params],
                    pc,
                    n8.div_ceil(256),
                    1,
                    cost.bytes(x_halves as f64 * 6.0),
                    true,
                );
                out.push(Piece {
                    stage,
                    cut: Cut::Units,
                    live: Live::Fixed(1),
                    row_seconds: 0.0,
                    weight_bytes: 0,
                    macs_per_row: 0,
                });
                (
                    if let Some(tile) = panel {
                        tile
                    } else if m.rows >= dense128_from() {
                        DENSE_WHX128
                    } else {
                        DENSE_WHX
                    },
                    DenseIo {
                        x: xb,
                        x_base: 0,
                        ..io
                    },
                )
            }
            _ if panel.is_some() => {
                return Err(Error::Missing(
                    "dense panel needs activation storage".into(),
                ));
            }
            _ => (DENSE_WH, io),
        };
        let staged = panel == Some(v);
        if staged
            && !compile_only()
            && (gpu.caps().max_shared_memory_size
                < v.shared_bytes(&F16Kind::Dense {
                    format: m.format,
                    cols: m.cols,
                }) + v.subgroups() * 1024
                || !gpu
                    .subgroup_size_range()
                    .is_some_and(|(lo, hi)| (lo..=hi).contains(&v.subgroup)))
        {
            return Err(Error::Missing(
                "dense panel needs shared storage and wave size control".into(),
            ));
        }
        let stripped = resident_weight.is_some();
        let (format, cols, epilogue) = (m.format, m.cols, &spec.epilogue);
        let parts = format_args!("dense {staged} {stripped} {v:?} {format:?} {cols} {epilogue:?}");
        let pipe = made(gpu, kernels, parts, v.subgroup, || {
            let source = if staged {
                pdense::source(&v, format, cols, epilogue)?
            } else {
                dense_glsl(&v, format, cols, epilogue)?
            };
            if stripped {
                resident::strip_source(source)
            } else {
                Ok(source)
            }
        })?;
        DENSE_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .entry(if panel.is_some() {
                pdense::key(&spec.label, m.rows, m.cols)
            } else {
                label_stem(&spec.label)
            })
            .or_insert_with(|| (m.rows, m.cols, v.name, Default::default()))
            .3
            .insert(p.name.to_string());
        let units = m.rows.div_ceil(v.tm());
        let stage = dense_stage(
            if panel.is_some() && spec.label.ends_with(" output") {
                format!(
                    "{} {} f16",
                    spec.label.trim_end_matches(" output"),
                    pdense::key(&spec.label, m.rows, m.cols)
                )
            } else {
                format!("{} f16", spec.label)
            },
            pipe,
            &v,
            sb,
            0,
            m.rows,
            0,
            m.cols,
            cost,
            &io,
            true,
        );
        out.push(Piece {
            stage,
            cut: Cut::Units,
            live: Live::Fixed(units),
            row_seconds: 0.0,
            weight_bytes: half_bytes,
            macs_per_row: u64::from(m.rows) * u64::from(m.cols),
        });
        return Ok(out);
    }
    let v = DENSE;
    let (format, cols, epilogue) = (m.format, m.cols, &spec.epilogue);
    let parts = format_args!("packed {v:?} {format:?} {cols} {epilogue:?}");
    let pipe = made(gpu, kernels, parts, v.subgroup, || {
        dense_glsl(&v, format, cols, epilogue)
    })?;
    for (i, seg) in p.segments.iter().enumerate() {
        let seg_rows = seg.units as u32;
        let units = seg_rows.div_ceil(v.tm());
        let stage = dense_stage(
            format!("{} rows {}.. f16", spec.label, seg.first_unit),
            pipe,
            &v,
            arena.buffer(seg.chunk),
            (seg.offset / 4) as u32,
            seg_rows,
            seg.first_unit as u32,
            m.cols,
            cost,
            &io,
            i == 0,
        );
        out.push(Piece {
            stage,
            cut: Cut::Units,
            live: Live::Fixed(units),
            row_seconds: 0.0,
            weight_bytes: seg.units * row_bytes,
            macs_per_row: seg.units * u64::from(m.cols),
        });
    }
    Ok(out)
}

/// The grouped expert kernel of the class for chunks of `rows` rows: route
/// tiles of 32 rows up to 4,095 rows, of 64 rows up to 8,191, of 128 rows
/// from 8,192 on (more rows per expert: one weight decode serves a taller
/// tile). Every choice gives the same values.
pub fn expert_for_rows(rows: u32) -> F16Variant {
    if rows >= 8192 {
        EXPERT128
    } else if rows >= 4096 {
        EXPERT64
    } else {
        EXPERT
    }
}

/// [`expert_for_rows`] for a path whose down-projection runs over the listed
/// columns ([`sparse`]): route tiles of at most 64 rows (the listed kernel
/// and the up-projection are both at their best there on the target
/// device). Every choice gives the same exact values.
pub fn expert_for(rows: u32, listed: bool) -> F16Variant {
    if listed && rows >= 4096 {
        EXPERT64
    } else {
        expert_for_rows(rows)
    }
}

/// The grouped expert kernel with route tiles of `tile_rows` rows (32, 64,
/// 96 or 128); `None` for another size.
pub fn expert_with_tile(tile_rows: u32) -> Option<F16Variant> {
    match tile_rows {
        32 => Some(EXPERT),
        64 => Some(EXPERT64),
        96 => Some(sparse::EXPERT96),
        128 => Some(EXPERT128),
        _ => None,
    }
}

/// The grouped expert kernel of a path: a route tile size chosen by hand
/// ([`expert_with_tile`]) or the choice by chunk size ([`expert_for`]).
pub fn expert_choice(rows: u32, listed: bool, tile_rows: u32) -> F16Variant {
    expert_with_tile(tile_rows).unwrap_or_else(|| expert_for(rows, listed))
}

/// [`expert_pipelines`] with the kernels that leave out token fragments
/// without a live route row ([`sparse::skip_empty_units`]); the same
/// values.
pub fn expert_pipelines_units(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: &ExpertShape,
    v: &F16Variant,
) -> Result<(PipelineId, PipelineId)> {
    det::ensure_deterministic(gpu, kernels)?;
    let mut make = |up: bool| {
        let parts = format_args!("expert units {up} {v:?} {shape:?}");
        made(gpu, kernels, parts, v.subgroup, || {
            sparse::skip_empty_units(&expert_glsl(v, shape, up)?)
        })
    };
    Ok((make(true)?, make(false)?))
}

/// Pipelines of the grouped expert kernels (up, down) of the class, variant
/// `v`.
pub fn expert_pipelines(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: &ExpertShape,
    v: &F16Variant,
) -> Result<(PipelineId, PipelineId)> {
    det::ensure_deterministic(gpu, kernels)?;
    let mut make = |up: bool| {
        let parts = format_args!("expert {up} {v:?} {shape:?}");
        made(gpu, kernels, parts, v.subgroup, || {
            expert_glsl(v, shape, up)
        })
    };
    Ok((make(true)?, make(false)?))
}

/// Every kernel source of the class for a model's dense matrices
/// (`(format, columns, tail)`) and expert shape: for filling a kernel cache.
pub fn sources(
    dense: &[(WeightFormat, u32, PfEpilogue)],
    expert: Option<&ExpertShape>,
) -> Result<Vec<(String, String)>> {
    let mut out = Vec::new();
    for (f, c, e) in dense {
        out.push(dense_glsl(&DENSE, *f, *c, e)?);
        out.push(dense_glsl(&DENSE_WH, *f, *c, e)?);
        out.push(cvt_glsl(*f, *c)?);
    }
    if let Some(s) = expert {
        for v in [EXPERT, EXPERT64, EXPERT128] {
            out.push(expert_glsl(&v, s, true)?);
            out.push(expert_glsl(&v, s, false)?);
        }
    }
    out.push(cvtx_glsl()?);
    for (f, c, e) in dense {
        out.push(dense_glsl(&DENSE_WHX, *f, *c, e)?);
        out.push(dense_glsl(&DENSE_WHX128, *f, *c, e)?);
        if matches!(e, PfEpilogue::Store) {
            out.push(dense_glsl_opts(&DENSE_WH, *f, *c, e, false)?);
        }
    }
    out.push(determinism_glsl(&DENSE)?);
    out.push(determinism_glsl(&DETERMINISM_SMALL)?);
    out.sort();
    out.dedup();
    Ok(out)
}

#[path = "prefill_f16_attn.rs"]
pub mod attn;
#[path = "prefill_f16_check.rs"]
pub mod check;
#[path = "prefill_f16_det.rs"]
pub(crate) mod det;
#[path = "prefill_direct_x.rs"]
pub mod direct_x;
#[path = "prefill_pdense.rs"]
pub mod pdense;
#[path = "prefill_resident.rs"]
pub mod resident;
#[path = "prefill_f16_sparse.rs"]
pub mod sparse;
#[path = "prefill_wide.rs"]
pub mod wide;
pub use det::{
    DETERMINISM_SMALL, Determinism, determinism, determinism_glsl, ensure_deterministic,
};
