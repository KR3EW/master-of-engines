//! Tuning scaffold on a real device: functional test only. Timings from a
//! development machine say nothing about the target device.

mod common;

use moe_vk::expert::ExpertPlan;
use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::selftest::{calibrate, measure_dense, measure_experts, measure_probes, self_test};
use moe_vk::tune::{
    DenseTune, ExpertTune, TuneStore, dense_form, expert_form, power_mode, tune_dense, tune_experts,
};
use moe_vk::{CostModel, Error};

#[test]
fn grid_search_checks_first_then_measures_in_turn_and_stores_the_winner() {
    let Some((mut gpu, mut kernels)) = common::gpu("tuning") else {
        return;
    };
    let grid = vec![
        RowPlan::WIDE,
        RowPlan {
            stagger: 7,
            ahead: 2,
            ..RowPlan::WIDE
        },
        RowPlan {
            local_size: 32,
            group_rows: 2,
            ..RowPlan::WIDE
        },
        // Not a valid plan: must be dropped with a note, not abort the search.
        RowPlan {
            group_rows: 3,
            ..RowPlan::WIDE
        },
    ];
    let cfg = DenseTune {
        format: WeightFormat::FP8,
        rows: 96,
        cols: 3072,
        stage: 4,
        copies: 3,
        rounds: 4,
        grid: grid.clone(),
        cost: CostModel::default(),
    };
    let out = tune_dense(&mut gpu, &mut kernels, &cfg).unwrap();
    assert_eq!(out.trials.len(), 4);
    for t in &out.trials[..3] {
        assert!(t.correct, "{}: {}", t.label, t.note);
        assert_eq!(t.seconds.len(), 4);
        assert!(t.bytes_per_s > 0.0);
    }
    assert!(!out.trials[3].correct);
    assert!(out.trials[3].seconds.is_empty());
    assert!(
        out.trials[3].note.contains("group_rows"),
        "{}",
        out.trials[3].note
    );
    let best = out.best.expect("a winner");
    assert!(best < 3);

    let dir = std::env::temp_dir().join(format!("moe-vk-tune-dev-{}", std::process::id()));
    let path = dir.join("tune.json");
    let key = TuneStore::key(
        gpu.caps(),
        &power_mode(),
        &dense_form(cfg.format, cfg.cols, cfg.stage),
    );
    let mut store = TuneStore::load(&path).unwrap();
    store.put_row_plan(&key, grid[best], out.trials[best].bytes_per_s);
    store.save().unwrap();
    // The next start finds the plan under the same device, driver and form.
    let again = TuneStore::load(&path).unwrap();
    assert_eq!(again.row_plan(&key).map(|p| p.0), Some(grid[best]));
    let other = TuneStore::key(
        gpu.caps(),
        &power_mode(),
        &dense_form(cfg.format, cfg.cols, 8),
    );
    assert!(again.row_plan(&other).is_none());
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir(&dir);
}

#[test]
fn self_test_and_short_measurements_run() {
    let Some((mut gpu, mut kernels)) = common::gpu("self test") else {
        return;
    };
    let checks = self_test(&mut gpu, &mut kernels, false);
    let failed: Vec<_> = checks.iter().filter(|c| !c.ok).collect();
    assert!(failed.is_empty(), "{failed:?}");
    // 3 upload modes, 7 formats x 4 stages, 4 expert stages.
    assert_eq!(checks.len(), 3 + 28 + 4);

    let cost = calibrate(&mut gpu, &mut kernels).unwrap();
    assert!(cost.weight_bytes_per_s >= 1e5);
    let dense = measure_dense(
        &mut gpu,
        &mut kernels,
        WeightFormat::FP8,
        128,
        3072,
        2,
        2,
        &cost,
    )
    .unwrap();
    assert_eq!(
        dense.iter().map(|m| m.stage).collect::<Vec<_>>(),
        vec![1, 2, 4, 8]
    );
    assert!(
        dense
            .iter()
            .all(|m| m.gb_per_s > 0.0 && m.weight_bytes == 128 * 3168)
    );
    let probes = measure_probes(&mut gpu, &mut kernels, 1 << 20, 2, &cost).unwrap();
    assert_eq!(probes.len(), 2);
    assert!(probes[0].gb_per_s > 0.0 && probes[0].weight_bytes == 1 << 20);
    assert_eq!(probes[1].dispatches, 256);
    assert!(probes[1].note.contains("per dispatch"));
    let small = moe_vk::kernelgen::ExpertShape {
        latent: 96,
        hidden: 512,
        top_k: 10,
    };
    let ex = measure_experts(&mut gpu, &mut kernels, small, 20, 2, Some(0.88), &cost).unwrap();
    assert_eq!(ex.len(), 8);
    // At 88 % zeros the skipping variant reads far less than the dense one.
    let (dense1, skip1) = (&ex[0], &ex[4]);
    assert!(dense1.kernel.contains("dense") && skip1.kernel.contains("skip"));
    assert!(skip1.weight_bytes * 10 < dense1.weight_bytes * 7);
    assert!(ex.iter().all(|m| m.dispatches == 3 && m.submissions == 1));
}

#[test]
fn a_submission_over_the_abort_limit_stops_the_run() {
    let Some((mut gpu, mut kernels)) = common::gpu("safety stop") else {
        return;
    };
    // An abort limit of zero seconds: the very first submission trips it.
    gpu.set_limits(0.3, 0.0);
    let err = calibrate(&mut gpu, &mut kernels).unwrap_err();
    assert!(matches!(err, Error::SafetyStop { .. }), "{err}");
}

#[test]
fn the_expert_block_is_tuned_the_same_way() {
    let Some((mut gpu, mut kernels)) = common::gpu("expert tuning") else {
        return;
    };
    let shape = moe_vk::kernelgen::ExpertShape {
        latent: 96,
        hidden: 512,
        top_k: 10,
    };
    let grid = vec![
        ExpertPlan::DEFAULT,
        ExpertPlan {
            up_group_rows: 16,
            up_ahead: 2,
            down_local_size: 96,
            ..ExpertPlan::DEFAULT
        },
        // Not a power of two: dropped with a note.
        ExpertPlan {
            up_local_size: 48,
            up_group_rows: 48,
            ..ExpertPlan::DEFAULT
        },
    ];
    let cfg = ExpertTune {
        shape,
        experts: 30,
        stage: 2,
        skip_zero: true,
        rounds: 3,
        grid: grid.clone(),
        cost: CostModel::default(),
    };
    let out = tune_experts(&mut gpu, &mut kernels, &cfg).unwrap();
    assert!(
        out.trials[0].correct && out.trials[1].correct,
        "{:?}",
        out.trials
    );
    assert!(!out.trials[2].correct && out.trials[2].seconds.is_empty());
    assert_eq!(out.trials[0].seconds.len(), 3);
    let best = out.best.expect("a winner");
    let dir = std::env::temp_dir().join(format!("moe-vk-tune-exp-{}", std::process::id()));
    let path = dir.join("tune.json");
    let key = TuneStore::key(gpu.caps(), &power_mode(), &expert_form(shape, 2, true));
    let mut store = TuneStore::load(&path).unwrap();
    store.put(&key, grid[best].to_json(), out.trials[best].bytes_per_s);
    store.save().unwrap();
    let again = TuneStore::load(&path).unwrap();
    let (plan, rate) = again.get(&key).expect("stored plan");
    assert_eq!(ExpertPlan::from_json(plan), Some(grid[best]));
    assert!(rate > 0.0);
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir(&dir);
}
