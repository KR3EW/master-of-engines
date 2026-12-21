//! The submission guard: every submission ends with a word the host checks
//! after the fence, so that a submission the driver reports as complete
//! although it did not run to its end is an error, not wrong numbers.

mod common;

use moe_vk::device::{BINDINGS, Cmd, GridSrc, PC_WORDS};
use moe_vk::{BufferId, DeviceConfig, Gpu, RunMode};

const STEP: &str = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 1) buffer B { float b[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    b[i] = b[i] * 0.5 + 1.0;
}
"#;

/// A device, the step kernel and a buffer of 64 floats; `None` skips.
fn setup(test: &str, guard: bool) -> Option<(Gpu, moe_vk::device::PipelineId, BufferId)> {
    let cfg = DeviceConfig {
        submission_guard: guard,
        ..DeviceConfig::for_test(common::SMALL_SHAPES_MIN_BUFFER_BYTES)
    };
    let (mut gpu, mut kernels) = common::gpu_with(test, cfg)?;
    let spirv = kernels.compiler.spirv(STEP).expect("compile");
    let p = gpu.pipeline("guard-test-step", &spirv).expect("pipeline");
    let b = gpu.create_buffer(64 * 4).expect("buffer");
    Some((gpu, p, b))
}

fn step(p: moe_vk::device::PipelineId, b: BufferId) -> Cmd {
    Cmd::Dispatch {
        pipeline: p,
        buffers: [b; BINDINGS],
        pc: [0; PC_WORDS],
        grid: GridSrc::Fixed([1, 1, 1]),
    }
}

/// `n` submissions, each one step behind a barrier.
fn steps(p: moe_vk::device::PipelineId, b: BufferId, n: usize) -> Vec<Vec<Cmd>> {
    (0..n).map(|_| vec![Cmd::Barrier, step(p, b)]).collect()
}

#[test]
fn guarded_sequences_run_and_give_the_same_values() {
    let Some((mut gpu, p, b)) = setup("guarded_sequences_run_and_give_the_same_values", true)
    else {
        return;
    };
    for mode in [RunMode::Measured, RunMode::Batched] {
        gpu.write_f32(b, 0, &[0.0; 64]).unwrap();
        let rec = gpu.record(&steps(p, b, 3)).unwrap();
        for _ in 0..4 {
            gpu.run(&rec, mode).expect("guarded replay");
        }
        gpu.free_recorded(rec);
        // Twelve steps of x -> x / 2 + 1 from 0.
        let mut want = 0.0f32;
        for _ in 0..12 {
            want = want * 0.5 + 1.0;
        }
        let got = gpu.read_f32(b, 0, 64).unwrap();
        assert!(
            got.iter().all(|v| v.to_bits() == want.to_bits()),
            "{mode:?}: {got:?}"
        );
    }
    gpu.run_once(&steps(p, b, 2)).expect("run_once");
    assert_eq!(gpu.guard_faults(), 0);
}

#[test]
fn a_submission_without_its_end_is_an_error() {
    let Some((mut gpu, p, b)) = setup("a_submission_without_its_end_is_an_error", true) else {
        return;
    };
    for mode in [RunMode::Batched, RunMode::Measured] {
        gpu.omit_guard_end_for_test(Some(1));
        let rec = gpu.record(&steps(p, b, 3)).unwrap();
        gpu.omit_guard_end_for_test(None);
        let e = gpu.run(&rec, mode).unwrap_err().to_string();
        assert!(
            e.contains("submission guard") && e.contains("submission 2 of 3"),
            "{mode:?}: {e}"
        );
        gpu.free_recorded(rec);
        // The device is still usable: a correct sequence runs.
        let rec = gpu.record(&steps(p, b, 3)).unwrap();
        gpu.run(&rec, mode).expect("replay after the fault");
        gpu.free_recorded(rec);
    }
    assert_eq!(gpu.guard_faults(), 2);
}

#[test]
fn sequences_longer_than_the_shared_guard_buffer() {
    let Some((mut gpu, p, b)) = setup("sequences_longer_than_the_shared_guard_buffer", true) else {
        return;
    };
    let rec = gpu.record(&steps(p, b, 1500)).unwrap();
    gpu.run(&rec, RunMode::Batched)
        .expect("long guarded sequence");
    gpu.free_recorded(rec);
    assert_eq!(gpu.guard_faults(), 0);
}

/// What the guard costs per submission (run by hand:
/// `cargo test -p moe-vk --test submission_guard -- --ignored --nocapture`).
/// Two devices, one with and one without the guard, take turns in blocks,
/// so that load from other processes hits both alike; the medians count.
#[test]
#[ignore]
fn guard_cost_per_submission() {
    let rounds = 30;
    let reps = 100;
    for subs in [1usize, 4, 16] {
        let Some((mut off, p0, b0)) = setup("guard_cost_per_submission", false) else {
            return;
        };
        let Some((mut on, p1, b1)) = setup("guard_cost_per_submission", true) else {
            return;
        };
        let r0 = off.record(&steps(p0, b0, subs)).unwrap();
        let r1 = on.record(&steps(p1, b1, subs)).unwrap();
        let mut t0 = Vec::new();
        let mut t1 = Vec::new();
        for round in 0..rounds + 2 {
            for (gpu, rec, out) in [(&mut off, &r0, &mut t0), (&mut on, &r1, &mut t1)] {
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    gpu.run(rec, RunMode::Batched).unwrap();
                }
                if round >= 2 {
                    out.push(t.elapsed().as_secs_f64() / f64::from(reps));
                }
            }
        }
        off.free_recorded(r0);
        on.free_recorded(r1);
        let median = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            v[v.len() / 2]
        };
        let (m0, m1) = (median(&mut t0), median(&mut t1));
        println!(
            "GUARD-COST submissions {subs}: replay without guard {:.1} us, with guard {:.1} us (medians of {rounds} blocks), guard {:.1} us per submission",
            m0 * 1e6,
            m1 * 1e6,
            (m1 - m0) * 1e6 / subs as f64
        );
    }
}
