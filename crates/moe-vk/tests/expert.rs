//! Routed-expert block against the scalar CPU reference, on a real device:
//! dense and zero-skipping down-projection, row stages 1 to 8, bit equality
//! where it is promised, and the bytes the skipping variant saves.

mod common;

use moe_vk::arena::{Arena, ArenaPlan, UploadMode};
use moe_vk::expert::{ExpertBlock, ExpertPass, ExpertPlan, ExpertSpec};
use moe_vk::expert_ref::{BlockReference, ExpertWeights, block_reference};
use moe_vk::kernelgen::ExpertShape;
use moe_vk::synth::{expert_bytes, random_experts as experts, random_selection as selection};
use moe_vk::{CostModel, Gpu, Kernels, RunMode};

const SMALL: ExpertShape = ExpertShape {
    latent: 96,
    hidden: 512,
    top_k: 10,
};
/// The routed experts of Mistral 5 Nano.
const REAL: ExpertShape = ExpertShape {
    latent: 768,
    hidden: 4096,
    top_k: 10,
};

struct Loaded {
    arena: Arena,
    placement: usize,
    shape: ExpertShape,
    count: u32,
}

fn load(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    experts: &[ExpertWeights],
    chunk_limit: u64,
) -> Loaded {
    let shape = experts[0].shape;
    let unit = u64::from(shape.record_words()) * 4;
    let mut plan = ArenaPlan::new(chunk_limit, 4096).unwrap();
    let placement = plan.place("experts", experts.len() as u64, unit).unwrap();
    let mut arena = Arena::create(gpu, plan).unwrap();
    let bytes = expert_bytes(experts);
    arena
        .upload(gpu, kernels, placement, &bytes, UploadMode::GpuCopy)
        .unwrap();
    Loaded {
        arena,
        placement,
        shape,
        count: experts.len() as u32,
    }
}

struct Run {
    y: Vec<f32>,
    pass: ExpertPass,
    dispatches: usize,
    submissions: usize,
}

#[allow(clippy::too_many_arguments)]
fn run_block(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    w: &Loaded,
    stage: u32,
    skip_zero: bool,
    x: &[f32],
    sel: &[u32],
    weights: &[f32],
    cost: &CostModel,
) -> Run {
    run_block_with(
        gpu,
        kernels,
        w,
        stage,
        skip_zero,
        x,
        sel,
        weights,
        cost,
        (64, 64, 0, 1),
        32,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_block_with(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    w: &Loaded,
    stage: u32,
    skip_zero: bool,
    x: &[f32],
    sel: &[u32],
    weights: &[f32],
    cost: &CostModel,
    up: (u32, u32, u32, u32),
    down_local_size: u32,
) -> Run {
    let live = (sel.len() / w.shape.top_k as usize) as u32;
    let (x_base, y_base) = (32u32, 8u32);
    let xb = gpu
        .create_buffer(u64::from(x_base + stage * w.shape.latent) * 4)
        .unwrap();
    let yb = gpu
        .create_buffer(u64::from(y_base + stage * w.shape.latent) * 4)
        .unwrap();
    gpu.write_f32(xb, u64::from(x_base), x).unwrap();
    let block = ExpertBlock::new(
        gpu,
        kernels,
        &w.arena,
        ExpertSpec {
            shape: w.shape,
            experts: w.count,
            placement: w.placement,
            stage,
            skip_zero,
            strict: true,
            plan: ExpertPlan {
                up_local_size: up.0,
                up_group_rows: up.1,
                up_stagger: up.2,
                up_ahead: up.3,
                down_local_size,
            },
            x: xb,
            x_base,
            y: yb,
            y_base,
        },
        cost,
    )
    .unwrap();
    let pass = block
        .run(gpu, sel, weights, live, RunMode::Measured)
        .unwrap();
    let y = gpu
        .read_f32(yb, u64::from(y_base), (live * w.shape.latent) as usize)
        .unwrap();
    let (dispatches, submissions) = (block.dispatches(), block.submissions());
    block.free(gpu);
    gpu.destroy_buffer(xb);
    gpu.destroy_buffer(yb);
    Run {
        y,
        pass,
        dispatches,
        submissions,
    }
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Largest deviation in units of the allowed tolerance, and the number of
/// values that are bit-identical to the reference.
fn check(got: &[f32], want: &BlockReference, what: &str) -> (f64, usize) {
    assert_eq!(got.len(), want.y.len());
    let mut worst = 0f64;
    let mut same = 0usize;
    for (i, (g, w)) in got.iter().zip(&want.y).enumerate() {
        if g.to_bits() == w.to_bits() {
            same += 1;
        }
        let diff = (f64::from(*g) - f64::from(*w)).abs();
        assert!(
            diff <= want.tol[i],
            "{what}: value {i}: device {g}, reference {w}, tolerance {:.3e}",
            want.tol[i]
        );
        worst = worst.max(diff / want.tol[i]);
    }
    (worst, same)
}

#[test]
fn block_matches_reference_for_every_row_stage() {
    let Some((mut gpu, mut kernels)) = common::gpu("expert stages") else {
        return;
    };
    let cost = CostModel::default();
    let count = 40;
    let ex = experts(SMALL, count, 1, None);
    let w = load(&mut gpu, &mut kernels, &ex, 1 << 26);
    let l = SMALL.latent as usize;
    let k = SMALL.top_k as usize;
    for stage in [1u32, 2, 4, 8] {
        let x = common::random_vec(stage as usize * l, 1.0, 50 + u64::from(stage));
        let (sel, weights) = selection(SMALL, count, stage, 60 + u64::from(stage));
        let want = block_reference(&ex, &x, &sel, &weights, stage as usize);
        let dense = run_block(
            &mut gpu,
            &mut kernels,
            &w,
            stage,
            false,
            &x,
            &sel,
            &weights,
            &cost,
        );
        let skip = run_block(
            &mut gpu,
            &mut kernels,
            &w,
            stage,
            true,
            &x,
            &sel,
            &weights,
            &cost,
        );
        let (worst, same) = check(&dense.y, &want, "dense");
        eprintln!(
            "experts small R={stage}: {} items, zero share {:.3}, {same} of {} values bit-equal to CPU, worst deviation {:.2e} of tolerance, w2 bytes {} dense / {} skipping",
            want.items,
            want.zero_fraction,
            want.y.len(),
            worst,
            dense.pass.down_bytes,
            skip.pass.down_bytes
        );
        // Promise: skipping zero columns gives the same bits as the dense variant.
        assert!(
            bits_equal(&dense.y, &skip.y),
            "R={stage}: skip differs from dense"
        );
        // Promise: a row gives the same bits alone and in the bundle.
        for n in 0..stage as usize {
            let alone = run_block(
                &mut gpu,
                &mut kernels,
                &w,
                1,
                true,
                &x[n * l..(n + 1) * l],
                &sel[n * k..(n + 1) * k],
                &weights[n * k..(n + 1) * k],
                &cost,
            );
            assert!(
                bits_equal(&alone.y, &skip.y[n * l..(n + 1) * l]),
                "R={stage}: row {n} differs from single"
            );
        }
        // One submission of three dispatches, whatever the number of rows.
        assert_eq!((dense.dispatches, dense.submissions), (3, 1));
        assert_eq!(dense.pass.stats.dispatches, 3);
        assert_eq!(dense.pass.items, want.items);
        // The kernel's own count of what it read.
        assert_eq!(
            dense.pass.columns_read,
            u64::from(want.items) * u64::from(SMALL.hidden)
        );
        assert_eq!(skip.pass.columns_read, want.columns_read);
        assert_eq!(skip.pass.blocks_read, want.blocks_read);
        assert_eq!(dense.pass.down_bytes, dense.pass.down_bytes_dense);
        assert!(skip.pass.down_bytes < dense.pass.down_bytes);
        // An expert chosen by several rows is read once.
        assert_eq!(
            dense.pass.up_bytes,
            u64::from(want.items) * u64::from(SMALL.w2_code_offset()) * 4
        );
        assert!(want.items < stage * SMALL.top_k || stage == 1);
    }
    // Fewer live rows than the stage: same bits as the same rows on their own stage.
    let x = common::random_vec(3 * l, 1.0, 90);
    let (sel, weights) = selection(SMALL, count, 3, 91);
    let on4 = run_block(
        &mut gpu,
        &mut kernels,
        &w,
        4,
        true,
        &x,
        &sel,
        &weights,
        &cost,
    );
    let on8 = run_block(
        &mut gpu,
        &mut kernels,
        &w,
        8,
        true,
        &x,
        &sel,
        &weights,
        &cost,
    );
    assert!(bits_equal(&on4.y, &on8.y));
    w.arena.free(&mut gpu);
}

#[test]
fn zero_shares_show_in_the_bytes_read() {
    let Some((mut gpu, mut kernels)) = common::gpu("expert zero shares") else {
        return;
    };
    let cost = CostModel::default();
    let count = 16;
    let l = SMALL.latent as usize;
    for share in [0.5f64, 0.75, 0.88] {
        let ex = experts(SMALL, count, 7 + (share * 100.0) as u64, Some(share));
        let w = load(&mut gpu, &mut kernels, &ex, 1 << 26);
        for stage in [1u32, 4] {
            // Positive inputs: the sign of every intermediate value is that of its w1 row.
            let x: Vec<f32> = common::random_vec(stage as usize * l, 1.0, 3)
                .iter()
                .map(|v| 0.05 + v.abs())
                .collect();
            let (sel, weights) = selection(SMALL, count, stage, 4);
            let want = block_reference(&ex, &x, &sel, &weights, stage as usize);
            let dense = run_block(
                &mut gpu,
                &mut kernels,
                &w,
                stage,
                false,
                &x,
                &sel,
                &weights,
                &cost,
            );
            let skip = run_block(
                &mut gpu,
                &mut kernels,
                &w,
                stage,
                true,
                &x,
                &sel,
                &weights,
                &cost,
            );
            check(&dense.y, &want, "dense");
            assert!(bits_equal(&dense.y, &skip.y), "share {share} R={stage}");
            assert_eq!(skip.pass.columns_read, want.columns_read);
            let read = skip.pass.columns_read as f64 / dense.pass.columns_read as f64;
            let bytes = skip.pass.down_bytes as f64 / dense.pass.down_bytes as f64;
            eprintln!(
                "zero share {share:.2} (measured {:.3}) R={stage}: columns read {:.3}, w2 bytes {} of {} ({:.1} %), whole block {:.1} % of dense",
                want.zero_fraction,
                read,
                skip.pass.down_bytes,
                dense.pass.down_bytes,
                100.0 * bytes,
                100.0 * (skip.pass.up_bytes + skip.pass.down_bytes) as f64
                    / (dense.pass.up_bytes + dense.pass.down_bytes) as f64
            );
            // The share of columns read is the share of non-zero intermediate
            // values (within the sampling noise of 512 hidden units).
            assert!((want.zero_fraction - share).abs() < 0.06);
            assert!((read - (1.0 - want.zero_fraction)).abs() < 0.03);
        }
        w.arena.free(&mut gpu);
    }
}

#[test]
fn real_shape_of_mistral_5_nano() {
    let Some((mut gpu, mut kernels)) = common::gpu("expert real shape") else {
        return;
    };
    let cost = CostModel::default();
    let count = 12;
    let ex = experts(REAL, count, 99, None);
    let w = load(&mut gpu, &mut kernels, &ex, moe_vk::device::BUFFER_LIMIT);
    let l = REAL.latent as usize;
    let k = REAL.top_k as usize;
    // Reference check with two rows (the scalar reference is slow in a debug build).
    let x = common::random_vec(8 * l, 1.0, 123);
    let (sel, weights) = selection(REAL, count, 8, 124);
    let want = block_reference(&ex, &x[..2 * l], &sel[..2 * k], &weights[..2 * k], 2);
    let dense = run_block(
        &mut gpu,
        &mut kernels,
        &w,
        2,
        false,
        &x[..2 * l],
        &sel[..2 * k],
        &weights[..2 * k],
        &cost,
    );
    let (worst, same) = check(&dense.y, &want, "real dense");
    eprintln!(
        "experts 768/4096 R=2: {} items, zero share {:.3}, {same} of {} bit-equal to CPU, worst deviation {:.2e} of tolerance",
        want.items,
        want.zero_fraction,
        want.y.len(),
        worst
    );
    // Eight rows: skipping equals dense, bundle equals single rows.
    let dense8 = run_block(
        &mut gpu,
        &mut kernels,
        &w,
        8,
        false,
        &x,
        &sel,
        &weights,
        &cost,
    );
    let skip8 = run_block(
        &mut gpu,
        &mut kernels,
        &w,
        8,
        true,
        &x,
        &sel,
        &weights,
        &cost,
    );
    assert!(bits_equal(&dense8.y, &skip8.y));
    assert!(bits_equal(&dense8.y[..2 * l], &dense.y));
    for n in [0usize, 5, 7] {
        let alone = run_block(
            &mut gpu,
            &mut kernels,
            &w,
            1,
            true,
            &x[n * l..(n + 1) * l],
            &sel[n * k..(n + 1) * k],
            &weights[n * k..(n + 1) * k],
            &cost,
        );
        assert!(
            bits_equal(&alone.y, &skip8.y[n * l..(n + 1) * l]),
            "row {n}"
        );
    }
    eprintln!(
        "experts 768/4096 R=8: {} items, {} dispatches, w1 {} bytes, w2 {} dense / {} skipping, longest submission {:.4} s",
        skip8.pass.items,
        skip8.pass.stats.dispatches,
        skip8.pass.up_bytes,
        dense8.pass.down_bytes,
        skip8.pass.down_bytes,
        skip8.pass.stats.longest_s.max(dense8.pass.stats.longest_s)
    );
    assert_eq!(skip8.pass.stats.dispatches, 3);
    w.arena.free(&mut gpu);
}

#[test]
fn chunks_and_submission_splits_do_not_change_results() {
    let Some((mut gpu, mut kernels)) = common::gpu("expert split") else {
        return;
    };
    let count = 40;
    let ex = experts(SMALL, count, 17, None);
    let l = SMALL.latent as usize;
    let x = common::random_vec(4 * l, 1.0, 18);
    let (sel, weights) = selection(SMALL, count, 4, 19);
    let cost = CostModel::default();
    let one = load(&mut gpu, &mut kernels, &ex, 1 << 26);
    let base = run_block(
        &mut gpu,
        &mut kernels,
        &one,
        4,
        true,
        &x,
        &sel,
        &weights,
        &cost,
    );
    one.arena.free(&mut gpu);
    // Records of 53 kB in chunks of 1 MiB: the block spans three buffers.
    let many = load(&mut gpu, &mut kernels, &ex, 1 << 20);
    assert_eq!(many.arena.plan().chunk_bytes().len(), 3);
    let chunked = run_block(
        &mut gpu,
        &mut kernels,
        &many,
        4,
        true,
        &x,
        &sel,
        &weights,
        &cost,
    );
    assert_eq!(chunked.dispatches, 7);
    assert_eq!(chunked.submissions, 1);
    assert!(bits_equal(&base.y, &chunked.y));
    assert_eq!(base.pass.columns_read, chunked.pass.columns_read);
    // A device estimated at 400 kB/s: the block is cut into several submissions.
    let slow = CostModel {
        weight_bytes_per_s: 400e3,
        seconds_per_dispatch: 20e-6,
    };
    let split = run_block(
        &mut gpu,
        &mut kernels,
        &many,
        4,
        true,
        &x,
        &sel,
        &weights,
        &slow,
    );
    assert!(split.submissions > 3, "{} submissions", split.submissions);
    assert!(bits_equal(&base.y, &split.y));
    many.arena.free(&mut gpu);
}

#[test]
fn bad_selections_are_refused() {
    let Some((mut gpu, mut kernels)) = common::gpu("expert errors") else {
        return;
    };
    let ex = experts(SMALL, 12, 5, None);
    let w = load(&mut gpu, &mut kernels, &ex, 1 << 26);
    let xb = gpu.create_buffer(4096).unwrap();
    let block = ExpertBlock::new(
        &mut gpu,
        &mut kernels,
        &w.arena,
        ExpertSpec {
            shape: SMALL,
            experts: 12,
            placement: w.placement,
            stage: 2,
            skip_zero: true,
            strict: true,
            plan: ExpertPlan::DEFAULT,
            x: xb,
            x_base: 0,
            y: xb,
            y_base: 512,
        },
        &CostModel::default(),
    )
    .unwrap();
    let ok: Vec<u32> = (0..10).collect();
    let wt = vec![0.1f32; 10];
    let mut twice = ok.clone();
    twice[3] = 2;
    let mut far = ok.clone();
    far[0] = 12;
    assert!(
        block
            .run(&mut gpu, &twice, &wt, 1, RunMode::Measured)
            .is_err()
    );
    assert!(
        block
            .run(&mut gpu, &far, &wt, 1, RunMode::Measured)
            .is_err()
    );
    assert!(block.run(&mut gpu, &ok, &wt, 3, RunMode::Measured).is_err());
    assert!(
        block
            .run(&mut gpu, &ok[..9], &wt[..9], 1, RunMode::Measured)
            .is_err()
    );
    // Replays: the hot-path mode (submit all, wait once) gives the same bits
    // as the measured mode, pass after pass.
    gpu.write_f32(xb, 0, &common::random_vec(SMALL.latent as usize, 1.0, 77))
        .unwrap();
    let measured = block.run(&mut gpu, &ok, &wt, 1, RunMode::Measured).unwrap();
    let first = gpu.read_f32(xb, 512, SMALL.latent as usize).unwrap();
    assert!(first.iter().any(|v| *v != 0.0));
    for _ in 0..20 {
        let batched = block.run(&mut gpu, &ok, &wt, 1, RunMode::Batched).unwrap();
        assert_eq!(batched.columns_read, measured.columns_read);
        assert_eq!(batched.stats.seconds.len(), 1);
        let again = gpu.read_f32(xb, 512, SMALL.latent as usize).unwrap();
        assert!(bits_equal(&first, &again));
    }
    block.free(&mut gpu);
    w.arena.free(&mut gpu);
}

#[test]
fn plan_parameters_of_the_block() {
    let Some((mut gpu, mut kernels)) = common::gpu("expert plan") else {
        return;
    };
    let count = 24;
    let ex = experts(SMALL, count, 41, None);
    let w = load(&mut gpu, &mut kernels, &ex, 1 << 26);
    let l = SMALL.latent as usize;
    let x = common::random_vec(4 * l, 1.0, 42);
    let (sel, weights) = selection(SMALL, count, 4, 43);
    let cost = CostModel::default();
    let want = block_reference(&ex, &x, &sel, &weights, 4);
    let base = run_block(
        &mut gpu,
        &mut kernels,
        &w,
        4,
        true,
        &x,
        &sel,
        &weights,
        &cost,
    );
    // Read-ahead of the up-projection and the group size of the
    // down-projection (also sizes that are not a power of two) change no bit.
    for (up, down) in [
        ((64, 64, 0, 2), 32),
        ((32, 32, 0, 1), 64),
        ((64, 64, 0, 1), 12),
        ((64, 64, 0, 3), 48),
    ] {
        let run = run_block_with(
            &mut gpu,
            &mut kernels,
            &w,
            4,
            true,
            &x,
            &sel,
            &weights,
            &cost,
            up,
            down,
        );
        assert!(bits_equal(&base.y, &run.y), "up {up:?} down {down}");
        assert_eq!(run.pass.columns_read, base.pass.columns_read);
    }
    // Lanes sharing a w1 row (1 of 3 blocks each, or 2 lanes) change the
    // summation of the up-projection: still within the reference tolerance,
    // skipping still equals dense, and the stagger changes nothing.
    for group_rows in [32u32, 16] {
        let up = (64, group_rows, 0, 1);
        let skip = run_block_with(
            &mut gpu,
            &mut kernels,
            &w,
            4,
            true,
            &x,
            &sel,
            &weights,
            &cost,
            up,
            32,
        );
        let dense = run_block_with(
            &mut gpu,
            &mut kernels,
            &w,
            4,
            false,
            &x,
            &sel,
            &weights,
            &cost,
            up,
            32,
        );
        let staggered = run_block_with(
            &mut gpu,
            &mut kernels,
            &w,
            4,
            true,
            &x,
            &sel,
            &weights,
            &cost,
            (64, group_rows, 5, 1),
            32,
        );
        check(&skip.y, &want, "interleaved up-projection");
        assert!(bits_equal(&skip.y, &dense.y));
        assert!(bits_equal(&skip.y, &staggered.y));
    }
    w.arena.free(&mut gpu);
}
