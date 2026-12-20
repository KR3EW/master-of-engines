//! Prefill kernels against the write kernels on a real device: every row of
//! a chunk must give the bits the write kernel gives for it.

mod common;

use moe_vk::arena::{Arena, ArenaPlan, UploadMode};
use moe_vk::dense::{DenseOp, DenseSpec};
use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::pack::{PackedMatrix, dense_reference};
use moe_vk::prefill::kern::{PfEpilogue, Tiling};
use moe_vk::prefill::ops::{PfCost, ProdSpec, prod_pieces};
use moe_vk::prefill::plan::{Group, Recorded, no_hook, plan};
use moe_vk::trunk::MatrixRef;
use moe_vk::{CostModel, Gpu, Kernels, RunMode};

/// Same bits up to the sign of a zero.
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a == 0.0 && b == 0.0)
}

fn upload(gpu: &mut Gpu, kernels: &mut Kernels, m: &PackedMatrix) -> (Arena, usize) {
    let mut ap = ArenaPlan::new(1 << 30, 4096).unwrap();
    let placement = ap.place("w", u64::from(m.rows), m.row_bytes()).unwrap();
    let mut arena = Arena::create(gpu, ap).unwrap();
    arena
        .upload(gpu, kernels, placement, &m.bytes(), UploadMode::GpuCopy)
        .unwrap();
    (arena, placement)
}

/// The write kernel over `rows` activation rows, eight at a time.
#[allow(clippy::too_many_arguments)]
fn write_kernel(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    arena: &Arena,
    placement: usize,
    m: &PackedMatrix,
    plan: RowPlan,
    x: &[f32],
    rows: usize,
) -> Vec<f32> {
    let xb = gpu.create_buffer(u64::from(8 * m.cols) * 4).unwrap();
    let yb = gpu.create_buffer(u64::from(8 * m.rows) * 4).unwrap();
    let op = DenseOp::new(
        gpu,
        kernels,
        arena,
        DenseSpec {
            format: m.format,
            rows: m.rows,
            cols: m.cols,
            placement,
            stage: 8,
            plan,
            strict: true,
            x: xb,
            x_base: 0,
            y: yb,
            y_base: 0,
        },
        &CostModel::default(),
    )
    .unwrap();
    let (c, r) = (m.cols as usize, m.rows as usize);
    let mut out = vec![0f32; rows * r];
    for start in (0..rows).step_by(8) {
        let live = 8.min(rows - start);
        gpu.write_f32(xb, 0, &x[start * c..(start + live) * c])
            .unwrap();
        op.run(gpu, live as u32, RunMode::Batched).unwrap();
        let y = gpu.read_f32(yb, 0, live * r).unwrap();
        out[start * r..(start + live) * r].copy_from_slice(&y);
    }
    gpu.destroy_buffer(xb);
    gpu.destroy_buffer(yb);
    out
}

#[allow(clippy::too_many_arguments)]
fn prefill_kernel(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    arena: &Arena,
    placement: usize,
    m: &PackedMatrix,
    plan_: RowPlan,
    tiling: Tiling,
    x: &[f32],
    rows: usize,
    budget_cost: &PfCost,
) -> (Vec<f32>, u32) {
    let (c, r) = (m.cols as usize, m.rows as usize);
    // Different bases per binding, so a swapped base shows up.
    let (x_base, y_base) = (16u32, 8u32);
    let xb = gpu
        .create_buffer(u64::from(x_base) * 4 + (rows * c * 4) as u64)
        .unwrap();
    let yb = gpu
        .create_buffer(u64::from(y_base) * 4 + (rows * r * 4) as u64)
        .unwrap();
    let pb = gpu.create_buffer(64).unwrap();
    gpu.write_f32(xb, u64::from(x_base), x).unwrap();
    let pieces = prod_pieces(
        gpu,
        kernels,
        arena,
        budget_cost,
        &ProdSpec {
            label: "w".into(),
            matrix: MatrixRef {
                placement,
                format: m.format,
                rows: m.rows,
                cols: m.cols,
                plan: plan_,
            },
            tiling,
            strict: true,
            epilogue: PfEpilogue::Store,
            x: xb,
            x_base,
            x_stride: m.cols,
            y: yb,
            y_base,
            y_stride: m.rows,
            epi_pc: [0; 5],
            params: pb,
            max_rows: rows as u32,
        },
    )
    .unwrap();
    let planned = plan(
        &[Group {
            label: "w".into(),
            pieces,
        }],
        rows as u32,
        0.3,
        budget_cost.seconds_per_dispatch,
    )
    .unwrap();
    let rec = Recorded::record(gpu, planned, budget_cost.seconds_per_dispatch).unwrap();
    let st = rec.run(gpu, rows as u32, &mut no_hook).unwrap();
    let y = gpu.read_f32(yb, u64::from(y_base), rows * r).unwrap();
    rec.free(gpu);
    for b in [xb, yb, pb] {
        gpu.destroy_buffer(b);
    }
    (y, st.submissions)
}

fn check(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let bad = got
        .iter()
        .zip(want)
        .filter(|(a, b)| !same(**a, **b))
        .count();
    if bad > 0 {
        let (i, (a, b)) = got
            .iter()
            .zip(want)
            .enumerate()
            .find(|(_, (a, b))| !same(**a, **b))
            .unwrap();
        panic!(
            "{name}: {bad} of {} values differ; first at {i}: {a:e} vs {b:e}",
            got.len()
        );
    }
}

#[test]
fn tiled_product_gives_the_bits_of_the_write_kernel() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("tiled_product_gives_the_bits_of_the_write_kernel")
    else {
        return;
    };
    let wo_plan = RowPlan {
        local_size: 64,
        group_rows: 2,
        grid_width: 8,
        stagger: 0,
        ahead: 1,
    };
    let one_lane = RowPlan {
        local_size: 64,
        group_rows: 64,
        grid_width: 1,
        stagger: 0,
        ahead: 1,
    };
    let cases = [
        (WeightFormat::FP8, 3072u32, RowPlan::WIDE, Tiling::DENSE),
        (
            WeightFormat::BF16,
            3072,
            RowPlan::WIDE,
            Tiling {
                prefetch: false,
                ..Tiling::DENSE
            },
        ),
        (WeightFormat::int(8), 1536, wo_plan, Tiling::DENSE),
        (
            WeightFormat::int(6),
            768,
            RowPlan::WIDE,
            Tiling {
                tm: 32,
                tn: 64,
                tmt: 2,
                tnt: 4,
                prefetch: true,
            },
        ),
        (WeightFormat::int(5), 768, wo_plan, Tiling::DENSE),
        (WeightFormat::int(4), 3072, RowPlan::WIDE, Tiling::DENSE),
        (WeightFormat::MXFP4, 768, one_lane, Tiling::EXPERT),
    ];
    for (i, (format, cols, plan_, tiling)) in cases.into_iter().enumerate() {
        let m = moe_vk::synth::random_matrix(format, 200, cols, 11 + i as u64);
        let rows = 77usize;
        let x = moe_vk::synth::random_vec(rows * cols as usize, 1.0, 99 + i as u64);
        let (arena, placement) = upload(&mut gpu, &mut kernels, &m);
        let want = write_kernel(
            &mut gpu,
            &mut kernels,
            &arena,
            placement,
            &m,
            plan_,
            &x,
            rows,
        );
        let (got, _) = prefill_kernel(
            &mut gpu,
            &mut kernels,
            &arena,
            placement,
            &m,
            plan_,
            tiling,
            &x,
            rows,
            &PfCost::default(),
        );
        let name = format!(
            "{} c{cols} lpr{} {}",
            format.name(),
            plan_.lanes_per_row(),
            tiling.name()
        );
        check(&name, &got, &want);
        // And the scalar twin (row-major per activation row).
        let twin = dense_reference(&m, plan_, &x, rows).values;
        check(&format!("{name} twin"), &got, &twin);
        arena.free(&mut gpu);
        eprintln!("ok {name}");
    }
}

#[test]
fn cutting_a_product_into_submissions_changes_no_bit() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("cutting_a_product_into_submissions_changes_no_bit")
    else {
        return;
    };
    let m = moe_vk::synth::random_matrix(WeightFormat::FP8, 512, 3072, 5);
    let rows = 130usize;
    let x = moe_vk::synth::random_vec(rows * 3072, 1.0, 6);
    let (arena, placement) = upload(&mut gpu, &mut kernels, &m);
    let (a, sa) = prefill_kernel(
        &mut gpu,
        &mut kernels,
        &arena,
        placement,
        &m,
        RowPlan::WIDE,
        Tiling::DENSE,
        &x,
        rows,
        &PfCost::default(),
    );
    // A very slow assumed rate: one tile per submission.
    let slow = PfCost {
        flops_per_s: 1.0e9,
        ..PfCost::default()
    };
    let (b, sb) = prefill_kernel(
        &mut gpu,
        &mut kernels,
        &arena,
        placement,
        &m,
        RowPlan::WIDE,
        Tiling::DENSE,
        &x,
        rows,
        &slow,
    );
    assert_eq!(sa, 1);
    assert!(sb > 1, "{sb} submissions");
    check("cut", &b, &a);
    arena.free(&mut gpu);
}

/// Short rate measurement (orientation only): `cargo test --release -p moe-vk
/// --test prefill_kernels -- --ignored --nocapture`.
#[test]
#[ignore]
fn rate_of_the_tiled_product() {
    let Some((mut gpu, mut kernels)) = common::gpu("rate_of_the_tiled_product") else {
        return;
    };
    for fused in [false, true] {
        let r = moe_vk::prefill::bench::arithmetic_limit(&mut gpu, &mut kernels, fused).unwrap();
        println!("limit fused={fused}: {:.3} TFLOP/s", r / 1e12);
    }
    for (zreg, split) in [(false, false), (true, false), (true, true)] {
        let t = moe_vk::prefill::bench::gdp_row_seconds(
            &mut gpu,
            &mut kernels,
            moe_vk::trunk_ref::GdpShape::NANO,
            512,
            zreg,
            split,
            3,
        )
        .unwrap();
        println!(
            "gdp state, Nano shape, registers {zreg}, split {split}: {:.1} us per row and layer",
            t * 1e6
        );
    }
    let tilings = moe_vk::prefill::bench::default_tilings();
    for (f, r, c) in [
        (WeightFormat::FP8, 3072u32, 3072u32),
        (WeightFormat::BF16, 4608, 3072),
    ] {
        let rates = moe_vk::prefill::bench::product_rates(
            &mut gpu,
            &mut kernels,
            f,
            r,
            c,
            RowPlan::WIDE,
            &[2048],
            &tilings,
            3,
            true,
        )
        .unwrap();
        for x in rates {
            println!("{}", x.to_json());
        }
    }
    // Without `precise` (not bit-equal; shows what the qualifier costs here).
    let fast = moe_vk::prefill::bench::product_rates(
        &mut gpu,
        &mut kernels,
        WeightFormat::FP8,
        3072,
        3072,
        RowPlan::WIDE,
        &[2048],
        &tilings[..4],
        3,
        false,
    )
    .unwrap();
    for x in fast {
        println!("{}", x.to_json());
    }
}

/// The capability check of the second family runs everywhere; its own small
/// device runs a plain kernel (the cooperative-matrix kernels need the
/// extension, which MoltenVK does not offer).
#[test]
fn second_family_probe_and_device_plumbing() {
    let Some((_gpu, mut kernels)) = common::gpu("second_family_probe_and_device_plumbing") else {
        return;
    };
    let support = moe_vk::prefill::coop::probe().unwrap();
    println!("{}", support.to_json());
    let mut dev = moe_vk::prefill::coop::CoopDevice::open(false).unwrap();
    let src = r#"#version 450
layout(local_size_x = 64) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
layout(std430, binding = 1) readonly buffer B1 { float x[]; } X;
layout(std430, binding = 2) buffer B2 { float y[]; } Y;
void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i < pc.p[0]) Y.y[i] = X.x[i] * 2.0;
}
"#;
    let spirv = kernels.compiler.spirv(src).unwrap();
    let b: Vec<usize> = (0..5).map(|_| dev.buffer(4096 * 4).unwrap()).collect();
    let x: Vec<u32> = (0..4096).map(|i| (i as f32).to_bits()).collect();
    dev.write_u32(b[1], 0, &x).unwrap();
    let mut pc = [0u32; 16];
    pc[0] = 4096;
    let t = dev
        .run(
            &spirv,
            [b[0], b[1], b[2], b[3], b[4]],
            pc,
            [64, 1, 1],
            2,
            None,
        )
        .unwrap();
    assert_eq!(t.len(), 2);
    let y = dev.read_f32(b[2], 0, 4096).unwrap();
    assert!(y.iter().enumerate().all(|(i, v)| *v == 2.0 * i as f32));
    if !support.usable() {
        assert!(moe_vk::prefill::coop::CoopDevice::open(true).is_err());
    }
}

/// The tiled indexer scores equal the untiled ones bit for bit; the time of
/// both at a few contexts (orientation): `--ignored --nocapture` for the
/// longer contexts.
fn indexer_case(contexts: &[u32]) {
    let Some((mut gpu, mut kernels)) = common::gpu("indexer_tiles") else {
        return;
    };
    let shape = moe_vk::attn::AttnShape::NANO;
    for &ctx in contexts {
        let rows = 256.min(ctx - 2048);
        let base =
            moe_vk::prefill::bench::indexer_scores(&mut gpu, &mut kernels, shape, ctx, rows, 0, 3)
                .unwrap();
        for tile in [4u32, 8] {
            let t = moe_vk::prefill::bench::indexer_scores(
                &mut gpu,
                &mut kernels,
                shape,
                ctx,
                rows,
                tile,
                3,
            )
            .unwrap();
            // Only the scores the rows own are written.
            let mut differ = 0;
            for r in 0..rows as usize {
                let cnt = (ctx - rows) as usize + r + 1;
                if cnt <= 2048 {
                    continue;
                }
                let o = r * ctx as usize;
                differ += t.scores[o..o + cnt]
                    .iter()
                    .zip(&base.scores[o..o + cnt])
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
            }
            println!(
                "indexer ctx {ctx}, {rows} rows: untiled {:.4} s ({:.0} MB keys), tile {tile}: {:.4} s ({:.0} MB keys), {differ} scores differ",
                base.seconds,
                base.key_bytes as f64 / 1e6,
                t.seconds,
                t.key_bytes as f64 / 1e6
            );
            assert_eq!(differ, 0);
        }
    }
}

#[test]
fn indexer_tiles_change_no_bit() {
    indexer_case(&[4096]);
}

#[test]
#[ignore]
fn indexer_tiles_at_long_contexts() {
    indexer_case(&[18432, 65536, 131072]);
}

/// The price of filling the context mirror per chunk: a device copy of the
/// old rows (orientation, `--ignored --nocapture`).
#[test]
#[ignore]
fn mirror_copy_rate() {
    let Some((mut gpu, _)) = common::gpu("mirror_copy_rate") else {
        return;
    };
    for mb in [64u64, 256, 671] {
        let bytes = mb << 20;
        let a = gpu.create_buffer(bytes).unwrap();
        let b = gpu.create_buffer(bytes).unwrap();
        let cmd = moe_vk::device::Cmd::Copy {
            src: a,
            src_offset: 0,
            dst: b,
            dst_offset: 0,
            bytes,
        };
        let mut best = f64::MAX;
        for _ in 0..4 {
            let st = gpu.run_once(&[vec![cmd.clone()]]).unwrap();
            best = best.min(st.total_s);
        }
        println!(
            "copy {mb} MiB: {:.4} s, {:.1} GB/s read",
            best,
            bytes as f64 / best / 1e9
        );
        gpu.destroy_buffer(a);
        gpu.destroy_buffer(b);
    }
}
