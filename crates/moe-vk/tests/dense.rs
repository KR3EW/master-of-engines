//! Dense product kernels against the scalar CPU reference, on a real device.
//! Shapes: trunk width 3072 of Mistral 5 Nano with a reduced number of rows.

mod common;

use moe_vk::arena::{Arena, ArenaPlan, UploadMode};
use moe_vk::dense::{DenseOp, DenseSpec};
use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::pack::{PackedMatrix, compare, dense_reference, tolerance};
use moe_vk::{CostModel, Gpu, Kernels, PassStats, RunMode};

struct Run {
    y: Vec<f32>,
    stats: PassStats,
    submissions: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_dense(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    m: &PackedMatrix,
    stage: u32,
    plan: RowPlan,
    x: &[f32],
    live: u32,
    chunk_limit: u64,
    cost: &CostModel,
) -> Run {
    let mut ap = ArenaPlan::new(chunk_limit, 4096).unwrap();
    let placement = ap.place("w", u64::from(m.rows), m.row_bytes()).unwrap();
    let mut arena = Arena::create(gpu, ap).unwrap();
    arena
        .upload(gpu, kernels, placement, &m.bytes(), UploadMode::GpuCopy)
        .unwrap();
    // Different offsets per binding, so a swapped base shows up.
    let (x_base, y_base) = (64u32, 24u32);
    let xb = gpu
        .create_buffer(u64::from(x_base + stage * m.cols) * 4)
        .unwrap();
    let yb = gpu
        .create_buffer(u64::from(y_base + stage * m.rows) * 4)
        .unwrap();
    gpu.write_f32(xb, u64::from(x_base), x).unwrap();
    let op = DenseOp::new(
        gpu,
        kernels,
        &arena,
        DenseSpec {
            format: m.format,
            rows: m.rows,
            cols: m.cols,
            placement,
            stage,
            plan,
            strict: true,
            x: xb,
            x_base,
            y: yb,
            y_base,
        },
        cost,
    )
    .unwrap();
    let submissions = op.submissions();
    let stats = op.run(gpu, live, RunMode::Measured).unwrap();
    let y = gpu
        .read_f32(yb, u64::from(y_base), (live * m.rows) as usize)
        .unwrap();
    op.free(gpu);
    gpu.destroy_buffer(xb);
    gpu.destroy_buffer(yb);
    arena.free(gpu);
    Run {
        y,
        stats,
        submissions,
    }
}

const FORMATS: [WeightFormat; 11] = [
    WeightFormat::FP8,
    WeightFormat::int(8),
    WeightFormat::int(6),
    WeightFormat::int(5),
    WeightFormat::int(4),
    WeightFormat::int_e4m4(8),
    WeightFormat::int_e4m4(6),
    WeightFormat::int_e4m4(5),
    WeightFormat::int_e4m4(4),
    WeightFormat::MXFP4,
    WeightFormat::BF16,
];

#[test]
fn every_format_and_row_stage_matches_the_reference() {
    let Some((mut gpu, mut kernels)) = common::gpu("dense formats") else {
        return;
    };
    let (rows, cols) = (80u32, 3072u32);
    let cost = CostModel::default();
    let tol = tolerance(cols as usize);
    for (fi, format) in FORMATS.iter().enumerate() {
        let m = common::random_matrix(*format, rows, cols, 100 + fi as u64);
        let x = common::random_vec(8 * cols as usize, 1.5, 200 + fi as u64);
        // Each activation row alone, with the one-row kernel.
        let alone: Vec<Vec<f32>> = (0..8)
            .map(|n| {
                let xn = &x[n * cols as usize..(n + 1) * cols as usize];
                run_dense(
                    &mut gpu,
                    &mut kernels,
                    &m,
                    1,
                    RowPlan::WIDE,
                    xn,
                    1,
                    1 << 24,
                    &cost,
                )
                .y
            })
            .collect();
        for stage in [1u32, 2, 4, 8] {
            let xs = &x[..(stage * cols) as usize];
            let run = run_dense(
                &mut gpu,
                &mut kernels,
                &m,
                stage,
                RowPlan::WIDE,
                xs,
                stage,
                1 << 24,
                &cost,
            );
            let want = dense_reference(&m, RowPlan::WIDE, xs, stage as usize);
            let c = compare(&run.y, &want, tol);
            eprintln!(
                "dense {:<10} R={stage}: {} values, {} bit-equal to CPU, max rel {:.2e}",
                format.name(),
                c.count,
                c.bit_equal,
                c.max_rel
            );
            assert_eq!(c.failures, 0, "{} R={stage}: {c:?}", format.name());
            // Promise: a row gives the same bits alone and in any bundle.
            for n in 0..stage as usize {
                let got = &run.y[n * rows as usize..(n + 1) * rows as usize];
                let same = got
                    .iter()
                    .zip(&alone[n])
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same,
                    "{} R={stage} row {n} differs from single",
                    format.name()
                );
            }
            assert_eq!(run.stats.weight_bytes, u64::from(rows) * m.row_bytes());
            assert_eq!(run.stats.submissions, 1);
            assert_eq!(run.stats.dispatches, 1);
        }
    }
}

#[test]
fn started_against_the_live_row_count() {
    let Some((mut gpu, mut kernels)) = common::gpu("dense live rows") else {
        return;
    };
    let (rows, cols) = (48u32, 3072u32);
    let cost = CostModel::default();
    let m = common::random_matrix(WeightFormat::FP8, rows, cols, 7);
    let x = common::random_vec(8 * cols as usize, 1.0, 8);
    let full = run_dense(
        &mut gpu,
        &mut kernels,
        &m,
        8,
        RowPlan::WIDE,
        &x,
        8,
        1 << 24,
        &cost,
    );
    // Three live rows on the four-row stage: the same bits as in the full bundle.
    let three = run_dense(
        &mut gpu,
        &mut kernels,
        &m,
        4,
        RowPlan::WIDE,
        &x[..3 * cols as usize],
        3,
        1 << 24,
        &cost,
    );
    assert_eq!(three.y.len(), 3 * rows as usize);
    assert!(
        three
            .y
            .iter()
            .zip(&full.y)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn plan_parameters_change_reads_not_results() {
    let Some((mut gpu, mut kernels)) = common::gpu("dense plan") else {
        return;
    };
    let (rows, cols) = (70u32, 3072u32);
    let cost = CostModel::default();
    let m = common::random_matrix(WeightFormat::FP8, rows, cols, 21);
    let x = common::random_vec(4 * cols as usize, 1.0, 22);
    let tol = tolerance(cols as usize);
    let base = run_dense(
        &mut gpu,
        &mut kernels,
        &m,
        4,
        RowPlan::WIDE,
        &x,
        4,
        1 << 24,
        &cost,
    );
    // Stagger, read-ahead and grid width never change a bit.
    for (stagger, ahead, grid_width) in [(7, 1, 16), (0, 2, 16), (13, 2, 5), (1, 1, 1), (0, 4, 64)]
    {
        let plan = RowPlan {
            stagger,
            ahead,
            grid_width,
            ..RowPlan::WIDE
        };
        let run = run_dense(&mut gpu, &mut kernels, &m, 4, plan, &x, 4, 1 << 24, &cost);
        assert!(
            run.y
                .iter()
                .zip(&base.y)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "plan {plan:?} changed the result"
        );
    }
    // Group size and rows per group define the summation; each matches its reference.
    for (local_size, group_rows) in [(32, 1), (64, 2), (64, 8), (128, 4), (64, 64), (16, 16)] {
        let plan = RowPlan {
            local_size,
            group_rows,
            stagger: 3,
            ..RowPlan::WIDE
        };
        let run = run_dense(&mut gpu, &mut kernels, &m, 4, plan, &x, 4, 1 << 24, &cost);
        let want = dense_reference(&m, plan, &x, 4);
        let c = compare(&run.y, &want, tol);
        eprintln!(
            "dense fp8 ls{local_size} gr{group_rows}: {} of {} bit-equal to CPU, max rel {:.2e}",
            c.bit_equal, c.count, c.max_rel
        );
        assert_eq!(c.failures, 0, "{plan:?}: {c:?}");
    }
}

#[test]
fn chunks_and_submission_splits_do_not_change_results() {
    let Some((mut gpu, mut kernels)) = common::gpu("dense split") else {
        return;
    };
    let (rows, cols) = (200u32, 3072u32);
    let m = common::random_matrix(WeightFormat::int(6), rows, cols, 31);
    let x = common::random_vec(2 * cols as usize, 1.0, 32);
    let cost = CostModel::default();
    let one = run_dense(
        &mut gpu,
        &mut kernels,
        &m,
        2,
        RowPlan::WIDE,
        &x,
        2,
        1 << 24,
        &cost,
    );
    assert_eq!(one.submissions, 1);
    // The matrix (538 kB) in chunks of 128 KiB: five segments, five dispatches.
    let chunked = run_dense(
        &mut gpu,
        &mut kernels,
        &m,
        2,
        RowPlan::WIDE,
        &x,
        2,
        128 << 10,
        &cost,
    );
    assert_eq!(chunked.stats.dispatches, 5);
    assert_eq!(chunked.submissions, 1);
    // A device estimated at 200 kB/s: the pass must be cut into submissions.
    let slow = CostModel {
        weight_bytes_per_s: 200e3,
        seconds_per_dispatch: 20e-6,
    };
    let split = run_dense(
        &mut gpu,
        &mut kernels,
        &m,
        2,
        RowPlan::WIDE,
        &x,
        2,
        1 << 24,
        &slow,
    );
    assert!(split.submissions >= 8, "{} submissions", split.submissions);
    assert_eq!(split.stats.seconds.len(), split.submissions);
    for other in [&chunked, &split] {
        assert!(
            other
                .y
                .iter()
                .zip(&one.y)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
