//! Rate measurements of the prefill kernels (self test and short
//! measurement on a device): FP32 rate of the tiled product per tiling and
//! chunk size, against the arithmetic limit of the device.

use std::time::Instant;

use serde_json::{Value, json};

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::device::Gpu;
use crate::error::Result;
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::kernels::Kernels;
use crate::trunk::MatrixRef;

use super::kern::{PfEpilogue, Tiling};
use super::ops::{PfCost, ProdSpec, prod_pieces};
use super::plan::{Group, Recorded, no_hook, plan};

/// One measured configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Rate {
    /// Weight format.
    pub format: String,
    /// Matrix rows and columns.
    pub shape: (u32, u32),
    /// Rows of the chunk.
    pub rows: u32,
    /// Tiling name.
    pub tiling: String,
    /// Median seconds of one product over the chunk.
    pub seconds: f64,
    /// FLOP per second (two per weight and row).
    pub flops_per_s: f64,
    /// Submissions per product.
    pub submissions: u32,
}

impl Rate {
    /// As JSON.
    pub fn to_json(&self) -> Value {
        json!({
            "format": self.format,
            "rows_x_cols": [self.shape.0, self.shape.1],
            "chunk": self.rows,
            "tiling": self.tiling,
            "seconds": self.seconds,
            "tflops": self.flops_per_s / 1e12,
            "submissions": self.submissions,
        })
    }
}

/// The tilings measured by default.
pub fn default_tilings() -> Vec<Tiling> {
    vec![
        Tiling::DENSE,
        Tiling {
            prefetch: false,
            ..Tiling::DENSE
        },
        Tiling {
            tm: 64,
            tn: 32,
            tmt: 4,
            tnt: 2,
            prefetch: true,
        },
        Tiling {
            tm: 32,
            tn: 32,
            tmt: 2,
            tnt: 2,
            prefetch: true,
        },
        Tiling {
            tm: 64,
            tn: 16,
            tmt: 4,
            tnt: 1,
            prefetch: true,
        },
        Tiling {
            tm: 16,
            tn: 64,
            tmt: 1,
            tnt: 4,
            prefetch: true,
        },
        Tiling {
            tm: 32,
            tn: 64,
            tmt: 2,
            tnt: 4,
            prefetch: true,
        },
    ]
}

/// Measures the tiled product `rows x cols` (format `format`, write-kernel
/// plan `plan_`) for every chunk size and tiling, `rounds` times each
/// (median).
#[allow(clippy::too_many_arguments)]
pub fn product_rates(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    format: WeightFormat,
    rows: u32,
    cols: u32,
    plan_: RowPlan,
    chunks: &[u32],
    tilings: &[Tiling],
    rounds: usize,
    strict: bool,
) -> Result<Vec<Rate>> {
    let m = crate::synth::random_matrix(format, rows, cols, 7);
    let mut ap = ArenaPlan::for_device(gpu.caps())?;
    let placement = ap.place("w", u64::from(m.rows), m.row_bytes())?;
    let mut arena = Arena::create(gpu, ap)?;
    arena.upload(gpu, kernels, placement, &m.bytes(), UploadMode::GpuCopy)?;
    let cmax = chunks.iter().copied().max().unwrap_or(64);
    let xb = gpu.create_buffer(u64::from(cmax) * u64::from(cols) * 4)?;
    let yb = gpu.create_buffer(u64::from(cmax) * u64::from(rows) * 4)?;
    let pb = gpu.create_buffer(64)?;
    let x = crate::synth::random_vec((cmax * cols) as usize, 1.0, 8);
    gpu.write_f32(xb, 0, &x)?;
    let mut out = Vec::new();
    // Pessimistic on purpose: a submission may be cut finer than needed on
    // a fast device (a few dispatches more), but never runs into the abort
    // limit on a slow one.
    let cost = PfCost {
        flops_per_s: 0.1e12,
        ..PfCost::default()
    };
    let result = (|| -> Result<()> {
        for &c in chunks {
            for t in tilings {
                let pieces = prod_pieces(
                    gpu,
                    kernels,
                    &arena,
                    &cost,
                    &ProdSpec {
                        label: "bench".into(),
                        matrix: MatrixRef {
                            placement,
                            format,
                            rows,
                            cols,
                            plan: plan_,
                        },
                        tiling: *t,
                        strict,
                        epilogue: PfEpilogue::Store,
                        x: xb,
                        x_base: 0,
                        x_stride: cols,
                        y: yb,
                        y_base: 0,
                        y_stride: rows,
                        epi_pc: [0; 5],
                        params: pb,
                        max_rows: c,
                    },
                )?;
                let planned = plan(
                    &[Group {
                        label: "bench".into(),
                        pieces,
                    }],
                    c,
                    gpu.config().budget_s * 0.5,
                    cost.seconds_per_dispatch,
                )?;
                let rec = Recorded::record(gpu, planned, cost.seconds_per_dispatch)?;
                let mut times = Vec::new();
                let mut subs = 0;
                // One warm-up round.
                for r in 0..=rounds {
                    let t0 = Instant::now();
                    let st = rec.run(gpu, c, &mut no_hook)?;
                    let s = t0.elapsed().as_secs_f64();
                    subs = st.submissions;
                    if r > 0 {
                        times.push(s);
                    }
                }
                rec.free(gpu);
                times.sort_by(|a, b| a.total_cmp(b));
                let med = times[times.len() / 2];
                out.push(Rate {
                    format: if strict {
                        format.name()
                    } else {
                        format!("{} (fast)", format.name())
                    },
                    shape: (rows, cols),
                    rows: c,
                    tiling: t.name(),
                    seconds: med,
                    flops_per_s: 2.0 * f64::from(rows) * f64::from(cols) * f64::from(c) / med,
                    submissions: subs,
                });
            }
        }
        Ok(())
    })();
    for b in [xb, yb, pb] {
        gpu.destroy_buffer(b);
    }
    arena.free(gpu);
    result.map(|_| out)
}

/// The arithmetic limit as the tiled kernels see it: a probe kernel with
/// eight independent chains per lane, either a `precise` multiplication
/// followed by a separate addition (what the bit-equal kernels must do) or
/// a fused multiply-add. Returns FLOP per second (two per step).
pub fn arithmetic_limit(gpu: &mut Gpu, kernels: &mut Kernels, fused: bool) -> Result<f64> {
    use crate::device::{BINDINGS, Cmd, GridSrc, PC_WORDS};
    let iters = 4096u32;
    let groups = 4096u32;
    let ls = 256u32;
    let mut src = crate::kernelgen::header(
        ls,
        true,
        if fused {
            "pf-probe-fma"
        } else {
            "pf-probe-muladd"
        },
    );
    src.push_str(&format!(
        "#define ITERS {iters}u\n#define FUSED {}\n",
        u32::from(fused)
    ));
    src.push_str(
        r#"
layout(std430, set = 0, binding = 1) buffer B1 { float o[]; } O;
void main() {
    uint g = gl_GlobalInvocationID.x;
    float b = uintBitsToFloat(pc.p[1]);
    float c = uintBitsToFloat(pc.p[2]);
    precise float a[8];
    for (uint i = 0u; i < 8u; i++) a[i] = float(g + i) * 1e-6;
    for (uint n = 0u; n < ITERS; n++) {
        for (uint i = 0u; i < 8u; i++) {
#if FUSED == 1
            a[i] = fma(a[i], b, c);
#else
            precise float m = a[i] * b;
            a[i] = m + c;
#endif
        }
    }
    float s = 0.0;
    for (uint i = 0u; i < 8u; i++) s += a[i];
    O.o[g] = s;
}
"#,
    );
    let spirv = kernels.compiler.spirv(&src)?;
    let pipe = gpu.pipeline(
        if fused {
            "pf-probe-fma"
        } else {
            "pf-probe-muladd"
        },
        &spirv,
    )?;
    let ob = gpu.create_buffer(u64::from(groups * ls) * 4)?;
    let mut pc = [0u32; PC_WORDS];
    pc[1] = 0.999_f32.to_bits();
    pc[2] = 1e-7_f32.to_bits();
    let mut buffers = [ob; BINDINGS];
    buffers[0] = ob;
    let cmd = Cmd::Dispatch {
        pipeline: pipe,
        buffers,
        pc,
        grid: GridSrc::Fixed([groups, 1, 1]),
    };
    let mut best = f64::MAX;
    let result = (|| -> Result<()> {
        for _ in 0..4 {
            let st = gpu.run_once(&[vec![cmd.clone()]])?;
            best = best.min(st.total_s);
        }
        Ok(())
    })();
    gpu.destroy_buffer(ob);
    result?;
    Ok(2.0 * 8.0 * f64::from(iters) * f64::from(groups * ls) / best)
}

/// Arithmetic of one token of Mistral 5 Nano (dense trunk and routed
/// experts, without attention over the context): the basis of the token
/// rates the self test derives from a measured FLOP rate.
pub const NANO_FLOP_PER_TOKEN: f64 = 10.3e9;

/// Checks on the device that the tiled product returns the bits of the
/// write kernel for every trunk format (the property the bit-equality of
/// the prefill rests on: the driver must honour `precise`).
pub fn check_bits(gpu: &mut Gpu, kernels: &mut Kernels) -> Result<Vec<(String, bool)>> {
    use crate::dense::{DenseOp, DenseSpec};
    let mut out = Vec::new();
    let cases = [
        (WeightFormat::FP8, 3072u32, RowPlan::WIDE),
        (WeightFormat::BF16, 3072, RowPlan::WIDE),
        (
            WeightFormat::BF16,
            1536,
            RowPlan {
                local_size: 64,
                group_rows: 2,
                grid_width: 8,
                stagger: 0,
                ahead: 1,
            },
        ),
        (WeightFormat::int(6), 3072, RowPlan::WIDE),
        (WeightFormat::int(5), 3072, RowPlan::WIDE),
        (WeightFormat::int(4), 3072, RowPlan::WIDE),
    ];
    for (i, (format, cols, plan_)) in cases.into_iter().enumerate() {
        let rows = 136u32;
        let live = 40usize;
        let m = crate::synth::random_matrix(format, rows, cols, 31 + i as u64);
        let x = crate::synth::random_vec(live * cols as usize, 1.0, 41 + i as u64);
        let mut ap = ArenaPlan::for_device(gpu.caps())?;
        let placement = ap.place("w", u64::from(rows), m.row_bytes())?;
        let mut arena = Arena::create(gpu, ap)?;
        let r = (|| -> Result<bool> {
            arena.upload(gpu, kernels, placement, &m.bytes(), UploadMode::GpuCopy)?;
            let xb = gpu.create_buffer((live * cols as usize * 4) as u64)?;
            let yb = gpu.create_buffer((live * rows as usize * 4) as u64)?;
            let wb = gpu.create_buffer(u64::from(8 * cols) * 4)?;
            let zb = gpu.create_buffer(u64::from(8 * rows) * 4)?;
            let pb = gpu.create_buffer(64)?;
            let inner = (|| -> Result<bool> {
                gpu.write_f32(xb, 0, &x)?;
                let cost = PfCost::default();
                let pieces = prod_pieces(
                    gpu,
                    kernels,
                    &arena,
                    &cost,
                    &ProdSpec {
                        label: "check".into(),
                        matrix: MatrixRef {
                            placement,
                            format,
                            rows,
                            cols,
                            plan: plan_,
                        },
                        tiling: Tiling {
                            tm: 64,
                            tn: 32,
                            tmt: 4,
                            tnt: 2,
                            prefetch: true,
                        },
                        strict: true,
                        epilogue: PfEpilogue::Store,
                        x: xb,
                        x_base: 0,
                        x_stride: cols,
                        y: yb,
                        y_base: 0,
                        y_stride: rows,
                        epi_pc: [0; 5],
                        params: pb,
                        max_rows: live as u32,
                    },
                )?;
                let planned = plan(
                    &[Group {
                        label: "check".into(),
                        pieces,
                    }],
                    live as u32,
                    gpu.config().budget_s * 0.5,
                    cost.seconds_per_dispatch,
                )?;
                let rec = Recorded::record(gpu, planned, cost.seconds_per_dispatch)?;
                let run = rec.run(gpu, live as u32, &mut no_hook);
                rec.free(gpu);
                run?;
                let got = gpu.read_f32(yb, 0, live * rows as usize)?;
                let op = DenseOp::new(
                    gpu,
                    kernels,
                    &arena,
                    DenseSpec {
                        format,
                        rows,
                        cols,
                        placement,
                        stage: 8,
                        plan: plan_,
                        strict: true,
                        x: wb,
                        x_base: 0,
                        y: zb,
                        y_base: 0,
                    },
                    &crate::kernels::CostModel::default(),
                )?;
                let mut same = true;
                for start in (0..live).step_by(8) {
                    let n = 8.min(live - start);
                    gpu.write_f32(
                        wb,
                        0,
                        &x[start * cols as usize..(start + n) * cols as usize],
                    )?;
                    op.run(gpu, n as u32, crate::device::RunMode::Batched)?;
                    let want = gpu.read_f32(zb, 0, n * rows as usize)?;
                    let g = &got[start * rows as usize..(start + n) * rows as usize];
                    same &= g
                        .iter()
                        .zip(&want)
                        .all(|(a, b)| a.to_bits() == b.to_bits() || (*a == 0.0 && *b == 0.0));
                }
                op.free(gpu);
                Ok(same)
            })();
            for b in [xb, yb, wb, zb, pb] {
                gpu.destroy_buffer(b);
            }
            inner
        })();
        arena.free(gpu);
        out.push((
            format!(
                "prefill/tiled=write/{}/c{cols}/lpr{}",
                format.name(),
                plan_.lanes_per_row()
            ),
            r?,
        ));
    }
    Ok(out)
}

/// The prefill part of the self test (`vk_selftest`): bit checks of the
/// tiled product against the write kernel, the arithmetic limit, FP32
/// rates of the first family on the shapes of Mistral 5 Nano per chunk size
/// and the token rate they imply; then the second family (cooperative
/// matrices) if the device offers it, with its rates and its deviation
/// from the first. `MOE_VK_PREFILL_CHUNKS` (comma list, default
/// `512,2048,4096`) sets the chunk sizes; `MOE_VK_NO_PREFILL` skips it.
pub fn selftest(gpu: &mut Gpu, kernels: &mut Kernels, measure: bool) -> Value {
    if std::env::var_os("MOE_VK_NO_PREFILL").is_some() {
        return json!({ "skipped": "MOE_VK_NO_PREFILL" });
    }
    let chunks: Vec<u32> = std::env::var("MOE_VK_PREFILL_CHUNKS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .filter(|v: &Vec<u32>| !v.is_empty())
        .unwrap_or_else(|| vec![512, 2048, 4096]);
    let mut out = json!({ "chunks": chunks });
    match check_bits(gpu, kernels) {
        Ok(v) => {
            out["bits"] = v
                .iter()
                .map(|(n, ok)| json!({ "check": n, "ok": ok }))
                .collect();
        }
        Err(e) => out["bits_error"] = json!(e.to_string()),
    }
    if !measure {
        return out;
    }
    let mut limits = json!({});
    for fused in [false, true] {
        match arithmetic_limit(gpu, kernels, fused) {
            Ok(r) => {
                limits[if fused {
                    "fma_tflops"
                } else {
                    "mul_add_tflops"
                }] = json!(r / 1e12)
            }
            Err(e) => limits["error"] = json!(e.to_string()),
        }
    }
    out["limit"] = limits;
    let mut gdp = json!({});
    for zreg in [false, true] {
        let k = if zreg {
            "state_in_registers_us_per_row"
        } else {
            "state_in_memory_us_per_row"
        };
        match gdp_row_seconds(gpu, kernels, moe_twin::trunk::GdpShape::NANO, 512, zreg, 3) {
            Ok(t) => gdp[k] = json!(t * 1e6),
            Err(e) => gdp[k] = json!(e.to_string()),
        }
    }
    out["gdp_sequential"] = gdp;
    // Shapes of Mistral 5 Nano: GDP input projections (BF16), feed-forward
    // w1 (FP8), GDP output (BF16, two rows per workgroup on the write path).
    let shapes = [
        (WeightFormat::BF16, 18528u32, 3072u32, RowPlan::WIDE),
        (WeightFormat::FP8, 12288, 3072, RowPlan::WIDE),
        (
            WeightFormat::BF16,
            3072,
            1536,
            RowPlan {
                local_size: 64,
                group_rows: 2,
                grid_width: 8,
                stagger: 0,
                ahead: 1,
            },
        ),
    ];
    let mut family1 = Vec::new();
    let tilings = default_tilings();
    for (f, r, c, p) in shapes {
        match product_rates(gpu, kernels, f, r, c, p, &chunks, &tilings, 3, true) {
            Ok(v) => family1.extend(v.iter().map(|x| {
                let mut j = x.to_json();
                j["nano_tokens_per_s_at_this_rate"] = json!(x.flops_per_s / NANO_FLOP_PER_TOKEN);
                j
            })),
            Err(e) => family1.push(json!({ "error": e.to_string() })),
        }
    }
    out["family1_fp32"] = json!(family1);
    // Second family.
    match super::coop::probe() {
        Ok(support) => {
            out["family2_support"] = support.to_json();
            if support.usable() {
                let mut rows = Vec::new();
                match super::coop::CoopDevice::open(true) {
                    Ok(mut dev) => {
                        for (f, r, c, _) in shapes.iter().take(2) {
                            for &n in &chunks {
                                match super::coop::measure_dense(
                                    &mut dev,
                                    *f,
                                    *r,
                                    *c,
                                    n,
                                    super::coop::CoopPlan::START,
                                    3,
                                ) {
                                    Ok(m) => rows.push(json!({
                                        "kernel": m.key,
                                        "chunk": m.rows,
                                        "seconds": m.seconds,
                                        "tflops": m.flops_per_s / 1e12,
                                        "nano_tokens_per_s_at_this_rate": m.flops_per_s / NANO_FLOP_PER_TOKEN,
                                        "max_rel_to_family1": m.max_rel_to_fp32,
                                        "twin_bit_equal": m.twin_bit_equal.iter().map(|(k, v)| json!({ "variant": k, "share": v })).collect::<Vec<_>>(),
                                    })),
                                    Err(e) => rows.push(json!({ "error": e.to_string() })),
                                }
                            }
                        }
                    }
                    Err(e) => rows.push(json!({ "error": e.to_string() })),
                }
                out["family2_fp16"] = json!(rows);
            }
        }
        Err(e) => out["family2_support"] = json!({ "error": e.to_string() }),
    }
    out
}

/// Seconds per row of the GDP state kernel over a chunk (the sequential
/// part of the prefill): `rows` rows of random projections in the shape
/// `shape`, one layer, state in registers or in memory. Median of
/// `rounds`.
pub fn gdp_row_seconds(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: moe_twin::trunk::GdpShape,
    rows: u32,
    zreg: bool,
    rounds: usize,
) -> Result<f64> {
    use super::kern::PfKey;
    use crate::device::{BINDINGS, Cmd, GridSrc, PC_WORDS};
    let key = PfKey::GdpState {
        heads: shape.heads,
        key_dim: shape.key_dim,
        value_dim: shape.value_dim,
        steps: shape.steps,
        eps_bits: 1e-5f32.to_bits(),
        zreg,
    };
    let pipe = super::ops::pipeline(gpu, kernels, &key)?;
    let pool = crate::gdp::GdpStatePool::new(gpu, shape, 1, 2)?;
    let proj_stride = shape.proj_rows().next_multiple_of(4);
    let gate = shape.gate_len().next_multiple_of(4);
    let work_words = u64::from(rows) * u64::from(proj_stride + gate);
    let work = gpu.create_buffer(work_words * 4)?;
    let params = gpu.create_buffer(u64::from(4 + 2 * shape.heads + shape.gate_len()) * 4 + 64)?;
    let ctl = gpu.create_buffer(64)?;
    let result = (|| -> Result<f64> {
        pool.zero(gpu, 0)?;
        let x = crate::synth::random_vec((rows * proj_stride) as usize, 1.0, 51);
        gpu.write_f32(work, 0, &x)?;
        let mut pw = vec![0f32; (2 * shape.heads + shape.gate_len()) as usize];
        for (i, v) in pw.iter_mut().enumerate() {
            *v = if i < shape.heads as usize { -0.5 } else { 0.1 };
        }
        // Word 0: empty snapshot table; parameters from word 4.
        gpu.write_u32(params, 0, &[0, 0, 0, 0])?;
        gpu.write_f32(params, 4, &pw)?;
        gpu.write_u32(ctl, 0, &[shape.heads, 1, 1, 0, shape.heads, rows, 0, 0])?;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = 0;
        pc[2] = proj_stride;
        pc[3] = 4;
        pc[4] = pool.slot_base(0);
        pc[5] = pool.z_offset(0);
        pc[6] = rows * proj_stride;
        pc[7] = gate;
        pc[8] = pool.slot_base(1);
        pc[9] = 0;
        pc[10] = 0;
        pc[11] = rows;
        let mut buffers = [ctl; BINDINGS];
        buffers[1] = pool.buffer;
        buffers[2] = work;
        buffers[3] = work;
        buffers[4] = params;
        buffers[5] = params;
        let cmd = Cmd::Dispatch {
            pipeline: pipe,
            buffers,
            pc,
            grid: GridSrc::Fixed([1, shape.heads, 1]),
        };
        let mut t = Vec::new();
        for _ in 0..=rounds {
            t.push(gpu.run_once(&[vec![cmd.clone()]])?.total_s);
        }
        t.remove(0);
        t.sort_by(|a, b| a.total_cmp(b));
        Ok(t[t.len() / 2] / f64::from(rows))
    })();
    for b in [work, params, ctl] {
        gpu.destroy_buffer(b);
    }
    pool.free(gpu);
    result
}
