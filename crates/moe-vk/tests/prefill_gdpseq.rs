//! Sequential GDP kernels of the prefill path against the per-head
//! reference kernel and the scalar twin: same bits (up to the sign of a
//! zero) for every plan, cut into submissions or not, with snapshots.

mod common;

use moe_vk::mathfn::same_bits;
use moe_vk::prefill::gdpseq::{self, GdpKernel, GdpSeqPlan, LayerCase, LayerRun, run_layer};
use moe_vk::trunk_ref::GdpShape;

fn diff(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .filter(|(x, y)| !same_bits(**x, **y))
        .count()
}

fn compare(what: &str, got: &LayerRun, want: &LayerRun, failures: &mut Vec<String>) {
    let finite = |v: &[f32]| v.iter().all(|x| x.is_finite()) && v.iter().any(|x| *x != 0.0);
    if !finite(&want.out) || !finite(&want.z) {
        failures.push(format!("{what}: reference not finite or all zero"));
    }
    let d = diff(&got.out, &want.out);
    let z = diff(&got.z, &want.z);
    let s: usize = got
        .snaps
        .iter()
        .zip(&want.snaps)
        .map(|(a, b)| diff(a, b))
        .sum();
    if d + z + s > 0 {
        failures.push(format!(
            "{what}: read-out {d}, state {z}, snapshots {s} differ"
        ));
    }
}

/// The plans the device can run (quad operations), each once.
fn plans(shape: &GdpShape) -> Vec<GdpSeqPlan> {
    gdpseq::device_plans(shape)
}

fn twin(case: &LayerCase, rows: usize) -> (Vec<f32>, Vec<f32>) {
    let p = case.params();
    let stride = LayerCase::proj_stride(&case.shape) as usize;
    let mut z = case.z0.clone();
    let mut out = Vec::new();
    for n in 0..rows {
        let row = &case.proj[n * stride..n * stride + case.shape.proj_rows() as usize];
        out.extend(moe_twin::trunk::gdp_state_ref(
            &case.shape,
            1e-5,
            &p,
            row,
            &mut z,
        ));
    }
    (out, z)
}

#[test]
fn sequential_plans_give_the_bits_of_the_reference() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("sequential_plans_give_the_bits_of_the_reference")
    else {
        return;
    };
    eprintln!("quad operations: {}", gdpseq::quad_support());
    let small = GdpShape {
        heads: 2,
        key_dim: 16,
        value_dim: 24,
        steps: 2,
        taps: 3,
    };
    let mut failures = Vec::new();
    for (shape, rows, snaps) in [
        (GdpShape::NANO, 64u32, vec![9u32, 40]),
        (small, 50, vec![0, 49]),
    ] {
        let case = LayerCase::random(shape, rows, 7, &snaps);
        let want = run_layer(&mut gpu, &mut kernels, &case, GdpKernel::Head, 1, 0).unwrap();
        // The reference against the twin (all rows).
        let (tout, tz) = twin(&case, rows as usize);
        let d = diff(&want.out, &tout) + diff(&want.z, &tz);
        if d > 0 {
            failures.push(format!(
                "reference {shape:?}: {d} values differ from the twin"
            ));
        }
        for plan in plans(&shape) {
            for segments in [1u32, 3] {
                let got = run_layer(
                    &mut gpu,
                    &mut kernels,
                    &case,
                    GdpKernel::Seq(plan),
                    segments,
                    0,
                )
                .unwrap();
                compare(
                    &format!("{shape:?} {} in {segments}", plan.name()),
                    &got,
                    &want,
                    &mut failures,
                );
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Rows of the long chunk: a chunk of the prefill path.
const LONG_CHUNK_ROWS: u32 = 2048;

/// The largest buffer [`run_layer`] creates for a chunk of `rows` rows in `shape`.
fn layer_buffer_bytes(shape: GdpShape, rows: u32) -> u64 {
    let case = LayerCase::random(shape, rows, 1, &[0, rows - 1]);
    gdpseq::layer_bytes(&case).into_iter().max().unwrap_or(0)
}

/// Nano shape over a long chunk, cut into 5 submissions, snapshots inside.
///
/// The work buffer of the chunk holds every row's projections, and with
/// [`LONG_CHUNK_ROWS`] rows it is larger than what the tests with small shapes
/// ask of a device. A device that offers it runs the whole chunk. A device with
/// smaller buffers (software Vulkan) runs the longest chunk whose buffers fit
/// the minimum of the small tests: still many rows per submission, five
/// submissions and a snapshot inside one of them.
#[test]
fn sequential_plans_over_a_long_chunk() {
    let Some((mut gpu, mut kernels)) = common::gpu("sequential_plans_over_a_long_chunk") else {
        return;
    };
    let shape = GdpShape::NANO;
    let limit = gpu.caps().max_buffer_bytes();
    let rows = if layer_buffer_bytes(shape, LONG_CHUNK_ROWS) <= limit {
        LONG_CHUNK_ROWS
    } else {
        let fit = (64..LONG_CHUNK_ROWS)
            .step_by(64)
            .rev()
            .find(|&r| layer_buffer_bytes(shape, r) <= common::SMALL_SHAPES_MIN_BUFFER_BYTES)
            .expect("a chunk of 64 rows fits the buffers of the small tests");
        eprintln!(
            "sequential_plans_over_a_long_chunk: the device offers buffers of {limit} bytes, \
             {LONG_CHUNK_ROWS} rows need {}: running {fit} rows",
            layer_buffer_bytes(shape, LONG_CHUNK_ROWS)
        );
        fit
    };
    assert!(rows >= 512, "{rows} rows are not a long chunk");
    let case = LayerCase::random(shape, rows, 11, &[rows / 2 - 1, rows - 1]);
    let want = run_layer(&mut gpu, &mut kernels, &case, GdpKernel::Head, 1, 0).unwrap();
    let mut failures = Vec::new();
    for plan in plans(&shape) {
        let got = run_layer(&mut gpu, &mut kernels, &case, GdpKernel::Seq(plan), 5, 0).unwrap();
        compare(&plan.name(), &got, &want, &mut failures);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Short measurement (orientation only): `cargo test --release -p moe-vk
/// --test prefill_gdpseq -- --ignored --nocapture`.
#[test]
#[ignore]
fn row_times() {
    let Some((mut gpu, mut kernels)) = common::gpu("row_times") else {
        return;
    };
    let shape = GdpShape::NANO;
    let rows_list: Vec<u32> = std::env::var("MOE_GDPSEQ_ROWS")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![512, 2048, 4096]);
    let only = std::env::var("MOE_GDPSEQ_ONLY").unwrap_or_default();
    let mut kernels_list = vec![GdpKernel::Head];
    kernels_list.extend(plans(&shape).into_iter().map(GdpKernel::Seq));
    kernels_list.retain(|k| only.split(',').any(|o| k.name() == o || o.is_empty()));
    for &rows in &rows_list {
        for &k in &kernels_list {
            if k == GdpKernel::Head && rows > 2048 {
                // The per-head kernel is slow at long chunks: timed at 512 and 2048 only.
                continue;
            }
            // Submissions of at most 1024 rows (the machine's abort limit).
            let r = gdpseq::row_seconds(&mut gpu, &mut kernels, shape, rows, k, 1024, 7).unwrap();
            let all: f64 = r.stage_s.iter().sum();
            let fast: f64 = r.stage_min_s.iter().sum();
            println!(
                "rows {rows:5} {:20} all {:8.3} us/row (fastest {:8.3})  prep {:8.3} ms  state {:8.3} ms ({:7.3} us/row, fastest {:7.3})  post {:7.3} ms",
                k.name(),
                all / f64::from(rows) * 1e6,
                fast / f64::from(rows) * 1e6,
                r.stage_s[0] * 1e3,
                r.stage_s[1] * 1e3,
                r.stage_s[1] / f64::from(rows) * 1e6,
                r.stage_min_s[1] / f64::from(rows) * 1e6,
                r.stage_s[2] * 1e3,
            );
        }
    }
    // The state of a whole chunk in one dispatch (default plan).
    let k = GdpKernel::Seq(gdpseq::usable(GdpSeqPlan::DEFAULT, &shape));
    for &rows in &rows_list {
        let r = gdpseq::row_seconds(&mut gpu, &mut kernels, shape, rows, k, rows, 7).unwrap();
        println!(
            "one dispatch {:20} rows {rows:5}: state {:8.3} ms (fastest {:8.3} ms), longest submission {:.4} s",
            k.name(),
            r.stage_s[1] * 1e3,
            r.stage_min_s[1] * 1e3,
            r.longest_s
        );
    }
}

/// Cross-checks (orientation only): the state stage with `precise` removed,
/// with all rows reading the inputs of row 0 (always cached), and both.
/// `cargo test --release -p moe-vk --test prefill_gdpseq probes -- --ignored --nocapture`.
#[test]
#[ignore]
fn probes() {
    let Some((mut gpu, mut kernels)) = common::gpu("probes") else {
        return;
    };
    let shape = GdpShape::NANO;
    let rows = 512u32;
    let case = LayerCase::random(shape, rows, 51, &[]);
    let row0 = |s: String| s.replace("uint yb = pc.p[1] + n * pc.p[2];", "uint yb = pc.p[1];");
    let noprec = |s: String| s.replace("precise ", "");
    let both = |s: String| noprec(row0(s));
    let same = |s: String| s;
    // Keys and query from registers instead of memory (packed, unrolled).
    let noload = |s: String| {
        noprec(s).replace(
            "#define LDK(i) XV.x[i]",
            "#define LDK(i) vec4(float(i) * 1e-9)",
        )
    };
    // No exchange between the lanes of a row.
    let noswap = |s: String| {
        noprec(s)
            .replace("subgroupQuadSwapHorizontal(", "(")
            .replace("subgroupQuadSwapVertical(", "(")
    };
    let edits: [(&str, &dyn Fn(String) -> String); 6] = [
        ("as-is", &same),
        ("row0", &row0),
        ("noprecise", &noprec),
        ("row0-noprecise", &both),
        ("noprecise-noload", &noload),
        ("noprecise-noswap", &noswap),
    ];
    let mut ks = vec![GdpKernel::Head];
    for p in [
        GdpSeqPlan::DEFAULT,
        GdpSeqPlan {
            lanes: 1,
            group_rows: 32,
            ..GdpSeqPlan::DEFAULT
        },
        GdpSeqPlan {
            packed: false,
            ..GdpSeqPlan::DEFAULT
        },
    ] {
        ks.push(GdpKernel::Seq(gdpseq::usable(p, &shape)));
    }
    for k in ks {
        for (tag, e) in &edits {
            let t =
                gdpseq::probe_state_seconds(&mut gpu, &mut kernels, &case, k, tag, *e, 9).unwrap();
            println!(
                "{:22} {:16} {:8.3} us/row",
                k.name(),
                tag,
                t / f64::from(rows) * 1e6
            );
        }
    }
}

/// Writes the GLSL of the reference and of every sequential plan into the
/// directory `MOE_GDPSEQ_DUMP` (for counting instructions).
#[test]
#[ignore]
fn dump_sources() {
    use moe_vk::prefill::kern::PfKey;
    let Some(dir) = std::env::var_os("MOE_GDPSEQ_DUMP") else {
        eprintln!("SKIP dump_sources: MOE_GDPSEQ_DUMP not set");
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).unwrap();
    let s = GdpShape::NANO;
    let mut keys = vec![
        PfKey::GdpState {
            heads: s.heads,
            key_dim: s.key_dim,
            value_dim: s.value_dim,
            steps: s.steps,
            eps_bits: 1e-5f32.to_bits(),
            zreg: true,
            split: false,
        },
        PfKey::GdpPack(gdpseq::GdpPackKey {
            shape: s,
            lanes: 4,
            scalars: false,
        }),
    ];
    for plan in GdpSeqPlan::candidates() {
        keys.push(PfKey::GdpSeq(gdpseq::GdpSeqKey { shape: s, plan }));
    }
    for k in keys {
        let name = k.id().replace('/', "_");
        std::fs::write(dir.join(format!("{name}.comp")), k.glsl().unwrap()).unwrap();
    }
}

/// The other sequential kernel of a GDP layer, the convolution over the
/// rows (one lane per channel), for the share of the sequential part:
/// `cargo test --release -p moe-vk --test prefill_gdpseq conv -- --ignored --nocapture`.
#[test]
#[ignore]
fn conv_row_time() {
    use moe_vk::device::{BINDINGS, Cmd, GridSrc, PC_WORDS};
    use moe_vk::prefill::kern::PfKey;
    let Some((mut gpu, mut kernels)) = common::gpu("conv_row_time") else {
        return;
    };
    let s = GdpShape::NANO;
    let ch = s.channels();
    let stride = LayerCase::proj_stride(&s);
    for rows in [512u32, 4096] {
        let pool = moe_vk::gdp::GdpStatePool::new(&mut gpu, s, 1, 2).unwrap();
        pool.zero(&mut gpu, 0).unwrap();
        let work = gpu.create_buffer(u64::from(rows * stride) * 4).unwrap();
        let params = gpu.create_buffer(u64::from(4 + ch * s.taps) * 4).unwrap();
        let ctl = gpu.create_buffer(64).unwrap();
        gpu.write_f32(
            work,
            0,
            &moe_vk::synth::random_vec((rows * stride) as usize, 1.0, 3),
        )
        .unwrap();
        gpu.write_u32(params, 0, &[0, 0, 0, 0]).unwrap();
        gpu.write_f32(
            params,
            4,
            &moe_vk::synth::random_vec((ch * s.taps) as usize, 0.3, 4),
        )
        .unwrap();
        gpu.write_u32(ctl, 0, &[1, 1, 1, 0, 1, rows, 0, 0]).unwrap();
        let pipe = moe_vk::prefill::ops::pipeline(
            &mut gpu,
            &mut kernels,
            &PfKey::Conv {
                channels: ch,
                taps: s.taps,
            },
        )
        .unwrap();
        let mut pc = [0u32; PC_WORDS];
        pc[1] = 0;
        pc[2] = stride;
        pc[3] = 4;
        pc[4] = pool.slot_base(0);
        pc[5] = pool.slot_base(1);
        pc[6] = 0;
        pc[7] = pool.window_offset(0);
        pc[11] = rows;
        let mut b = [ctl; BINDINGS];
        b[1] = pool.buffer;
        b[2] = work;
        b[3] = work;
        b[4] = params;
        b[5] = params;
        let cmd = Cmd::Dispatch {
            pipeline: pipe,
            buffers: b,
            pc,
            grid: GridSrc::Fixed([1, ch.div_ceil(64), 1]),
        };
        let mut t: Vec<f64> = (0..7)
            .map(|_| {
                gpu.run_once(&[vec![cmd.clone()]])
                    .unwrap()
                    .seconds
                    .iter()
                    .sum()
            })
            .collect();
        t.sort_by(|a, b| a.total_cmp(b));
        println!(
            "conv rows {rows}: fastest {:.3} us/row, median {:.3} us/row",
            t[0] / f64::from(rows) * 1e6,
            t[3] / f64::from(rows) * 1e6
        );
        for x in [work, params, ctl] {
            gpu.destroy_buffer(x);
        }
        pool.free(&mut gpu);
    }
}

/// The convolution rig: the row kernel of the prefill path against the
/// twin, whole and cut into submissions, with snapshots of the window.
#[test]
fn convolution_kernel_gives_the_bits_of_the_twin() {
    use moe_vk::prefill::gdpconv::{self, ConvCase, ConvKernel};
    let Some((mut gpu, mut kernels)) = common::gpu("convolution_kernel_gives_the_bits_of_the_twin")
    else {
        return;
    };
    let mut ledger = moe_vk::variant::rig::Ledger::search();
    let small = GdpShape {
        heads: 2,
        key_dim: 16,
        value_dim: 24,
        steps: 2,
        taps: 3,
    };
    for (shape, rows, snaps) in [
        (GdpShape::NANO, 70u32, vec![0u32, 33]),
        (small, 21, vec![20]),
    ] {
        let case = ConvCase::random(shape, rows, 5, &snaps);
        let mut ks = vec![ConvKernel::Rows];
        ks.extend(
            gdpconv::ConvParPlan::candidates()
                .into_iter()
                .map(ConvKernel::Par),
        );
        for block in [4, 16, 32] {
            for lanes in [1, 2, 4] {
                ks.push(ConvKernel::Fused(moe_vk::prefill::gdpfuse::FusePlan {
                    block: block.max(shape.taps - 1),
                    lanes,
                }));
            }
        }
        for k in ks {
            let want = gdpconv::twin_of(&case, k);
            for seg in [rows, 16, 1] {
                let run =
                    gdpconv::run_conv_in(&mut gpu, &mut kernels, &case, k, seg, 0, &mut ledger)
                        .unwrap();
                assert_eq!(
                    gdpconv::differences(&run, &want),
                    (0, 0, 0),
                    "{shape:?} {} in submissions of {seg}",
                    k.name()
                );
            }
        }
    }
    assert_eq!(ledger.held, 0);
}

/// Plans that expect keys and query packed by the fused convolution, on
/// such input, against the per-head kernel on the plain input.
#[test]
fn prepacked_plans_give_the_bits_of_the_reference() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("prepacked_plans_give_the_bits_of_the_reference")
    else {
        return;
    };
    let mut failures = Vec::new();
    for shape in [
        GdpShape::NANO,
        GdpShape {
            heads: 2,
            key_dim: 16,
            value_dim: 24,
            steps: 2,
            taps: 3,
        },
    ] {
        let case = LayerCase::random(shape, 48, 13, &[7, 30]);
        let want = run_layer(&mut gpu, &mut kernels, &case, GdpKernel::Head, 1, 0).unwrap();
        for plan in plans(&shape) {
            if !plan.packed || plan.wave > 0 {
                continue;
            }
            let pp = GdpSeqPlan {
                prepacked: true,
                ..plan
            };
            let input = gdpseq::prepack_case(&case, pp.lanes);
            let got = run_layer(&mut gpu, &mut kernels, &input, GdpKernel::Seq(pp), 3, 0).unwrap();
            compare(
                &format!("{shape:?} {}", pp.name()),
                &got,
                &want,
                &mut failures,
            );
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
