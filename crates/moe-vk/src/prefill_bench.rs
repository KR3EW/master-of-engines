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
    for (zreg, split) in [(false, false), (true, false), (true, true)] {
        let k = match (zreg, split) {
            (false, _) => "state_in_memory_us_per_row",
            (true, false) => "state_in_registers_us_per_row",
            (true, true) => "state_split_norms_us_per_row",
        };
        match gdp_row_seconds(
            gpu,
            kernels,
            moe_twin::trunk::GdpShape::NANO,
            512,
            zreg,
            split,
            3,
        ) {
            Ok(t) => gdp[k] = json!(t * 1e6),
            Err(e) => gdp[k] = json!(e.to_string()),
        }
    }
    // Every kernel of the GDP state (reference and sequential plans), the
    // bit check of each plan and the best one.
    gdp["kernels"] = super::gdpseq::selftest_section(gpu, kernels, &chunks, 5);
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
    out["blocks"] = block_section(gpu, kernels);
    // Indexer scores of 256 query rows at the end of long contexts: untiled
    // and in tiles (`MOE_VK_PREFILL_INDEXER_CONTEXTS`, default 18432,65536).
    let mut idx = Vec::new();
    for ctx in env_list("MOE_VK_PREFILL_INDEXER_CONTEXTS", &[18432, 65536]) {
        for tile in [0u32, 8, 16] {
            match indexer_scores(
                gpu,
                kernels,
                moe_twin::attn::AttnShape::NANO,
                ctx,
                256,
                tile,
                2,
            ) {
                Ok(r) => idx.push(json!({
                    "context": ctx,
                    "rows": 256,
                    "tile": tile,
                    "seconds": r.seconds,
                    "key_gb_read": r.key_bytes as f64 / 1e9,
                })),
                Err(e) => idx.push(json!({ "context": ctx, "tile": tile, "error": e.to_string() })),
            }
        }
    }
    out["indexer"] = json!(idx);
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
    split: bool,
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
        split,
    };
    let pipe = super::ops::pipeline(gpu, kernels, &key)?;
    let pool = crate::gdp::GdpStatePool::new(gpu, shape, 1, 2)?;
    let proj_stride = shape.proj_rows().next_multiple_of(4);
    let gate = shape.gate_len().next_multiple_of(4);
    let norms = (shape.heads * (shape.steps + 1)).next_multiple_of(4);
    let work_words = u64::from(rows) * u64::from(proj_stride + gate + norms);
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
        // Norms (split variant): after the read-out, filled with ones.
        pc[12] = rows * (proj_stride + gate);
        pc[13] = norms;
        gpu.write_f32(work, u64::from(pc[12]), &vec![1.0; (rows * norms) as usize])?;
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

/// What [`indexer_scores`] measured.
#[derive(Debug, Clone, PartialEq)]
pub struct IndexerRate {
    /// Context (positions scored by the last row).
    pub context: u32,
    /// Query rows.
    pub rows: u32,
    /// Rows per tile (`0`: untiled).
    pub tile: u32,
    /// Median seconds of the scores of all rows.
    pub seconds: f64,
    /// Key bytes the kernel reads (each key once per row or per tile).
    pub key_bytes: u64,
    /// The scores, for comparing variants.
    pub scores: Vec<f32>,
}

/// Measures the indexer scores of `rows` query rows at the end of a context
/// of `context` positions (row `r` scores `context - rows + r + 1`
/// positions), untiled or in tiles of `tile` rows. Random keys and queries.
pub fn indexer_scores(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: moe_twin::attn::AttnShape,
    context: u32,
    rows: u32,
    tile: u32,
    rounds: usize,
) -> Result<IndexerRate> {
    use super::attn::{PfAttnKernel, PfAttnKey};
    use super::ops::{Cut, Live, Piece, work};
    use crate::device::PC_WORDS;
    let key = PfAttnKey {
        kernel: if tile > 0 {
            PfAttnKernel::ScoreTiled(tile)
        } else {
            PfAttnKernel::Score
        },
        shape,
        context,
        strict: true,
    };
    let glsl = key.glsl()?;
    let spirv = kernels.compiler.spirv(&glsl)?;
    let pipe = gpu.pipeline(&key.id(), &spirv)?;
    let (ih, di) = (shape.idx_heads, shape.idx_dim);
    let qwords = rows * ih * di;
    let om = qwords.next_multiple_of(4);
    let awb = gpu.create_buffer(u64::from(om + rows * 8) * 4)?;
    let mirror = gpu.create_buffer(u64::from(context) * u64::from(di) * 4)?;
    let scores = gpu.create_buffer(u64::from(rows) * u64::from(context) * 4)?;
    let params = gpu.create_buffer(64)?;
    let result = (|| -> Result<IndexerRate> {
        gpu.write_f32(awb, 0, &crate::synth::random_vec(qwords as usize, 1.0, 61))?;
        let w: Vec<f32> = (0..rows * 8).map(|i| 0.1 + (i % 7) as f32 * 0.03).collect();
        gpu.write_f32(awb, u64::from(om), &w)?;
        gpu.write_f32(
            mirror,
            0,
            &crate::synth::random_vec((context * di) as usize, 1.0, 62),
        )?;
        let mut pc = [0u32; PC_WORDS];
        pc[4] = 0;
        pc[5] = context - rows;
        pc[7] = om;
        pc[9] = 0;
        let (x, units) = if tile > 0 {
            (
                context.div_ceil(super::attn::LS_SCORE_TILED),
                rows.div_ceil(tile),
            )
        } else {
            (context.div_ceil(64), rows)
        };
        let piece = Piece {
            cut: Cut::Units,
            ..Piece::plain(
                work(
                    "indexer scores".into(),
                    pipe,
                    [params, awb, mirror, params, scores],
                    pc,
                    x,
                    units,
                    1e-4,
                    true,
                ),
                Live::Fixed(units),
            )
        };
        let planned = plan(
            &[Group {
                label: "scores".into(),
                pieces: vec![piece],
            }],
            rows,
            gpu.config().budget_s * 0.5,
            1e-5,
        )?;
        let rec = Recorded::record(gpu, planned, 1e-5)?;
        let mut times = Vec::new();
        let run = (|| -> Result<()> {
            for r in 0..=rounds {
                let st = rec.run(gpu, rows, &mut no_hook)?;
                if r > 0 {
                    times.push(st.seconds.iter().sum::<f64>());
                }
            }
            Ok(())
        })();
        rec.free(gpu);
        run?;
        times.sort_by(|a, b| a.total_cmp(b));
        let out = gpu.read_f32(scores, 0, (rows * context) as usize)?;
        let per = if tile > 0 {
            u64::from(rows.div_ceil(tile))
        } else {
            u64::from(rows)
        };
        Ok(IndexerRate {
            context,
            rows,
            tile,
            seconds: times[times.len() / 2],
            key_bytes: per * u64::from(context) * u64::from(di) * 4,
            scores: out,
        })
    })();
    for b in [awb, mirror, scores, params] {
        gpu.destroy_buffer(b);
    }
    result
}

/// Routes of a chunk, grouped by expert: tile table and pair list as the
/// prefill path lays them out (tiles of `tile_rows` pairs, rows ascending
/// within an expert). Random choice of `top_k` distinct experts per row.
#[derive(Debug, Clone, PartialEq)]
pub struct HostRoutes {
    /// Tile records: expert, first pair, rows, spare.
    pub tiles: Vec<u32>,
    /// Activation row of every pair.
    pub pairs: Vec<u32>,
    /// Experts with at least one row.
    pub experts_used: u32,
}

impl HostRoutes {
    /// Random routes of `rows` rows over `experts` experts.
    pub fn random(rows: u32, experts: u32, top_k: u32, tile_rows: u32, seed: u64) -> HostRoutes {
        let mut rng = crate::synth::Rng(seed | 1);
        let mut of: Vec<Vec<u32>> = vec![Vec::new(); experts as usize];
        for n in 0..rows {
            let mut chosen: Vec<u32> = Vec::new();
            while chosen.len() < top_k.min(experts) as usize {
                let e = rng.below(u64::from(experts)) as u32;
                if !chosen.contains(&e) {
                    chosen.push(e);
                }
            }
            for e in chosen {
                of[e as usize].push(n);
            }
        }
        let mut tiles = Vec::new();
        let mut pairs = Vec::new();
        let mut used = 0;
        for (e, rows_of) in of.iter().enumerate() {
            if rows_of.is_empty() {
                continue;
            }
            used += 1;
            for part in rows_of.chunks(tile_rows as usize) {
                tiles.extend_from_slice(&[e as u32, pairs.len() as u32, part.len() as u32, 0]);
                pairs.extend_from_slice(part);
            }
        }
        HostRoutes {
            tiles,
            pairs,
            experts_used: used,
        }
    }

    /// Number of tiles.
    pub fn tile_count(&self) -> u32 {
        (self.tiles.len() / 4) as u32
    }
}

/// The shapes of one block of Mistral 5 Nano for the self test: the dense
/// products of a GDP mixer (input projections, output) and of the shared
/// expert, and the routed experts of a MoE sublayer.
pub const BLOCK_DENSE: [(WeightFormat, u32, u32); 4] = [
    (WeightFormat::BF16, 18528, 3072),
    (WeightFormat::BF16, 3072, 1536),
    (WeightFormat::FP8, 4096, 3072),
    (WeightFormat::FP8, 3072, 4096),
];

/// Multiply-adds per token of the block (dense part, routed experts).
pub fn block_macs(shape: moe_twin::expert::ExpertShape) -> (f64, f64) {
    let dense: f64 = BLOCK_DENSE
        .iter()
        .map(|(_, r, c)| f64::from(*r) * f64::from(*c))
        .sum();
    let experts = f64::from(shape.top_k) * 2.0 * f64::from(shape.latent) * f64::from(shape.hidden);
    (dense, experts)
}

/// What one family did on a block.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockRate {
    /// Rows of the chunk.
    pub rows: u32,
    /// Seconds of the dense part.
    pub dense_s: f64,
    /// Seconds of the routed experts (up and down).
    pub experts_s: f64,
    /// Tiles of the expert kernels.
    pub tiles: u32,
    /// Outputs of the down-projection (pairs × latent), for comparisons.
    pub down: Vec<f32>,
}

impl BlockRate {
    /// Tokens per second of the block.
    pub fn tokens_per_s(&self) -> f64 {
        f64::from(self.rows) / (self.dense_s + self.experts_s).max(1e-12)
    }
    /// As JSON, with the rates.
    pub fn to_json(&self, shape: moe_twin::expert::ExpertShape) -> Value {
        let (dm, em) = block_macs(shape);
        let r = f64::from(self.rows);
        json!({
            "chunk": self.rows,
            "dense_s": self.dense_s,
            "experts_s": self.experts_s,
            "dense_tflops": 2.0 * dm * r / self.dense_s.max(1e-12) / 1e12,
            "experts_tflops_needed_work": 2.0 * em * r / self.experts_s.max(1e-12) / 1e12,
            "tiles": self.tiles,
            "block_tokens_per_s": self.tokens_per_s(),
            "nano_tokens_per_s_at_this_rate": self.tokens_per_s() * 2.0 * (dm + em) / NANO_FLOP_PER_TOKEN,
        })
    }
}

/// The block with the first family (the prefill path's F32 kernels):
/// dense products over `rows` rows, then the grouped expert up- and
/// down-projection over random routes of `experts` experts.
#[allow(clippy::too_many_arguments)]
pub fn block_family1(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: moe_twin::expert::ExpertShape,
    experts: u32,
    rows: u32,
    routes: &HostRoutes,
    latent_in: &[f32],
    rounds: usize,
    strict: bool,
) -> Result<BlockRate> {
    use super::kern::{PfDownKey, PfKey, PfProdKey, RowSource};
    use super::ops::{Cut, Live, Piece, pipeline, work};
    use crate::device::PC_WORDS;
    let mut ap = ArenaPlan::for_device(gpu.caps())?;
    let mats: Vec<_> = BLOCK_DENSE
        .iter()
        .enumerate()
        .map(|(i, (f, r, c))| crate::synth::random_matrix(*f, *r, *c, 70 + i as u64))
        .collect();
    let mut places = Vec::new();
    for (i, m) in mats.iter().enumerate() {
        places.push(ap.place(&format!("m{i}"), u64::from(m.rows), m.row_bytes())?);
    }
    let erec = u64::from(shape.record_words()) * 4;
    let ep = ap.place("experts", u64::from(experts), erec)?;
    let mut arena = Arena::create(gpu, ap)?;
    let pairs = routes.pairs.len() as u64;
    let cols_max = BLOCK_DENSE.iter().map(|(_, _, c)| *c).max().unwrap_or(1);
    let rows_max = BLOCK_DENSE.iter().map(|(_, r, _)| *r).max().unwrap_or(1);
    let xb = gpu.create_buffer(u64::from(rows) * u64::from(cols_max) * 4)?;
    let yb = gpu.create_buffer(u64::from(rows) * u64::from(rows_max) * 4)?;
    let lb = gpu.create_buffer((latent_in.len() as u64).max(4) * 4)?;
    let hb = gpu.create_buffer((pairs * u64::from(shape.hidden)).max(4) * 4)?;
    let zb = gpu.create_buffer((pairs * u64::from(shape.latent)).max(4) * 4)?;
    let tb = gpu.create_buffer(((routes.tiles.len() + routes.pairs.len()) as u64).max(4) * 4)?;
    let pb = gpu.create_buffer(64)?;
    let result = (|| -> Result<BlockRate> {
        for (m, p) in mats.iter().zip(&places) {
            arena.upload(gpu, kernels, *p, &m.bytes(), UploadMode::GpuCopy)?;
        }
        // Experts in groups, so that the host never holds all of them.
        for first in (0..experts).step_by(32) {
            let n = 32.min(experts - first);
            let ex = crate::synth::random_experts(shape, n, 90 + u64::from(first), None);
            arena.upload_units(
                gpu,
                kernels,
                ep,
                u64::from(first),
                &crate::synth::expert_bytes(&ex),
                UploadMode::GpuCopy,
            )?;
        }
        gpu.write_f32(
            xb,
            0,
            &crate::synth::random_vec((rows * cols_max) as usize, 1.0, 71),
        )?;
        gpu.write_f32(lb, 0, latent_in)?;
        let mut table = routes.tiles.clone();
        table.extend_from_slice(&routes.pairs);
        gpu.write_u32(tb, 0, &table)?;
        let cost = PfCost {
            flops_per_s: 0.1e12,
            ..PfCost::default()
        };
        // Dense part.
        let mut dense = Vec::new();
        for (m, p) in mats.iter().zip(&places) {
            dense.extend(prod_pieces(
                gpu,
                kernels,
                &arena,
                &cost,
                &ProdSpec {
                    label: "dense".into(),
                    matrix: MatrixRef {
                        placement: *p,
                        format: m.format,
                        rows: m.rows,
                        cols: m.cols,
                        plan: RowPlan::WIDE,
                    },
                    tiling: Tiling {
                        tm: 64,
                        tn: 32,
                        tmt: 4,
                        tnt: 2,
                        prefetch: true,
                    },
                    strict,
                    epilogue: PfEpilogue::Store,
                    x: xb,
                    x_base: 0,
                    x_stride: m.cols,
                    y: yb,
                    y_base: 0,
                    y_stride: m.rows,
                    epi_pc: [0; 5],
                    params: pb,
                    max_rows: rows,
                },
            )?);
        }
        // Experts.
        let place = arena.plan().placement(ep)?;
        let [seg] = place.segments.as_slice() else {
            return Err(crate::error::Error::Plan(
                "experts must lie in one arena buffer".into(),
            ));
        };
        let chunk = arena.buffer(seg.chunk);
        let tiles = routes.tile_count();
        let tiling = Tiling::EXPERT;
        let up = pipeline(
            gpu,
            kernels,
            &PfKey::Prod(PfProdKey {
                format: WeightFormat::MXFP4,
                cols: shape.latent,
                lpr: 1,
                tiling,
                strict,
                epilogue: PfEpilogue::Act {
                    clamp_bits: 16f32.to_bits(),
                },
                source: RowSource::Expert { rows: shape.hidden },
            }),
        )?;
        let dk = PfDownKey {
            shape,
            tm: if shape.latent.is_multiple_of(128) {
                128
            } else {
                32
            },
            tn: tiling.tn,
            tqt: if shape.latent.is_multiple_of(128) {
                2
            } else {
                1
            },
            tnt: 4,
            strict,
        };
        let down = pipeline(gpu, kernels, &PfKey::Down(dk))?;
        let tile_s = cost
            .flops(2.0 * f64::from(tiling.tn) * f64::from(shape.hidden) * f64::from(shape.latent));
        let mut pc = [0u32; PC_WORDS];
        pc[2] = (seg.offset / 4) as u32;
        pc[3] = shape.record_words();
        pc[4] = 0;
        pc[5] = shape.latent;
        pc[6] = 0;
        pc[9] = 0;
        pc[10] = routes.tiles.len() as u32;
        let cut = |w| Piece {
            cut: Cut::Units,
            ..Piece::plain(w, Live::Fixed(tiles))
        };
        let up_piece = cut(work(
            "experts up".into(),
            up,
            [chunk, lb, hb, pb, tb],
            pc,
            shape.hidden.div_ceil(tiling.tm),
            tiles,
            tile_s,
            true,
        ));
        let mut pc = [0u32; PC_WORDS];
        pc[2] = (seg.offset / 4) as u32;
        pc[3] = shape.record_words();
        pc[4] = 0;
        pc[5] = 0;
        pc[9] = 0;
        let down_piece = cut(work(
            "experts down".into(),
            down,
            [chunk, hb, zb, pb, tb],
            pc,
            shape.latent.div_ceil(dk.tm),
            tiles,
            tile_s,
            true,
        ));
        let budget = gpu.config().budget_s * 0.5;
        let time = |gpu: &mut Gpu, pieces: Vec<Piece>| -> Result<f64> {
            let planned = plan(
                &[Group {
                    label: "block".into(),
                    pieces,
                }],
                rows,
                budget,
                cost.seconds_per_dispatch,
            )?;
            let rec = Recorded::record(gpu, planned, cost.seconds_per_dispatch)?;
            let mut t = Vec::new();
            let r = (|| -> Result<()> {
                for i in 0..=rounds {
                    let st = rec.run(gpu, rows, &mut no_hook)?;
                    if i > 0 {
                        t.push(st.seconds.iter().sum::<f64>());
                    }
                }
                Ok(())
            })();
            rec.free(gpu);
            r?;
            t.sort_by(|a, b| a.total_cmp(b));
            Ok(t[t.len() / 2])
        };
        let dense_s = time(gpu, dense)?;
        let experts_s = time(gpu, vec![up_piece, down_piece])?;
        let down_out = gpu.read_f32(zb, 0, (pairs * u64::from(shape.latent)) as usize)?;
        Ok(BlockRate {
            rows,
            dense_s,
            experts_s,
            tiles,
            down: down_out,
        })
    })();
    for b in [xb, yb, lb, hb, zb, tb, pb] {
        gpu.destroy_buffer(b);
    }
    arena.free(gpu);
    result
}

fn env_list(name: &str, default: &[u32]) -> Vec<u32> {
    std::env::var(name)
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .filter(|v: &Vec<u32>| !v.is_empty())
        .unwrap_or_else(|| default.to_vec())
}

/// A whole block (dense products of a GDP mixer and a shared expert, routed
/// experts up and down) per chunk size, for both families: tokens per
/// second, the deviation of the second family from the first (on the
/// down-projection outputs, relative to their RMS), and the price of fused
/// multiply-add (the first family without `precise`, where the compiler may
/// contract; next to the probe lines in `limit`).
/// `MOE_VK_PREFILL_BLOCK_CHUNKS` (default `512,4096`) and
/// `MOE_VK_PREFILL_EXPERTS` (default 512) set the sizes.
pub fn block_section(gpu: &mut Gpu, kernels: &mut Kernels) -> Value {
    let shape = moe_twin::expert::ExpertShape {
        latent: 768,
        hidden: 4096,
        top_k: 10,
    };
    let chunks = env_list("MOE_VK_PREFILL_BLOCK_CHUNKS", &[512, 4096]);
    let experts = env_list("MOE_VK_PREFILL_EXPERTS", &[512])[0].clamp(shape.top_k, 512);
    let support = super::coop::probe().ok();
    let mut dev2 = match &support {
        Some(s) if s.usable() => super::coop::CoopDevice::open(true).ok(),
        _ => None,
    };
    let mut rows_out = Vec::new();
    for &c in &chunks {
        let routes = HostRoutes::random(c, experts, shape.top_k, 16, 81 + u64::from(c));
        let latent = crate::synth::random_vec((c * shape.latent) as usize, 1.0, 82);
        let mut row =
            json!({ "chunk": c, "experts": experts, "experts_used": routes.experts_used });
        let f1 = block_family1(gpu, kernels, shape, experts, c, &routes, &latent, 2, true);
        match &f1 {
            Ok(b) => row["family1_fp32"] = b.to_json(shape),
            Err(e) => row["family1_fp32"] = json!({ "error": e.to_string() }),
        }
        match block_family1(gpu, kernels, shape, experts, c, &routes, &latent, 2, false) {
            Ok(b) => {
                let mut j = b.to_json(shape);
                j["note"] = json!(
                    "without `precise`: the compiler may fuse multiply and add; not bit-equal"
                );
                if let Ok(s) = &f1 {
                    j["speedup_over_family1"] = json!(s.dense_s.max(1e-12) / b.dense_s.max(1e-12));
                }
                row["family1_contracted"] = j;
            }
            Err(e) => row["family1_contracted"] = json!({ "error": e.to_string() }),
        }
        if let Some(dev) = dev2.as_mut() {
            let mut dense_s = 0.0;
            let mut dense_err = None;
            for (f, r, k) in BLOCK_DENSE {
                match super::coop::measure_dense(dev, f, r, k, c, super::coop::CoopPlan::START, 2) {
                    Ok(m) => dense_s += m.seconds,
                    Err(e) => dense_err = Some(e.to_string()),
                }
            }
            match super::coop::experts_family2(dev, shape, experts, &routes, &latent, 2) {
                Ok((experts_s, z)) => {
                    let b = BlockRate {
                        rows: c,
                        dense_s,
                        experts_s,
                        tiles: routes.tile_count(),
                        down: Vec::new(),
                    };
                    let mut j = b.to_json(shape);
                    if let Some(e) = dense_err {
                        j["dense_error"] = json!(e);
                    }
                    if let Ok(f) = &f1 {
                        let rms = (f.down.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>()
                            / f.down.len().max(1) as f64)
                            .sqrt();
                        let dev_max = f
                            .down
                            .iter()
                            .zip(&z)
                            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).abs())
                            .fold(0.0, f64::max);
                        j["deviation_from_family1_over_rms"] = json!(dev_max / rms.max(1e-30));
                        j["speedup_over_family1"] =
                            json!(f.tokens_per_s().max(1e-12).recip() * b.tokens_per_s());
                    }
                    row["family2_fp16"] = j;
                }
                Err(e) => row["family2_fp16"] = json!({ "error": e.to_string() }),
            }
        } else {
            row["family2_fp16"] = json!("not available on this device");
        }
        rows_out.push(row);
    }
    json!(rows_out)
}
