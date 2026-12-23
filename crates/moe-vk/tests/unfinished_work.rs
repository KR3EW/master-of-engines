//! Nothing goes back to the driver while it may still be working with it: after a wait that ran
//! out, a wait that failed, and work that was refused while earlier work was under way. No
//! device needed: the driver that computes nothing counts what it gets back too early.

use moe_vk::device::{Cmd, RunMode, WALK_DEVICES, WalkDevice};
use moe_vk::null_driver::{self, Answer};
use moe_vk::{DeviceConfig, Gpu};

fn open(guard: bool) -> Gpu {
    null_driver::enable(WALK_DEVICES[0]);
    let mut gpu = Gpu::new(DeviceConfig {
        cache_walk: Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap()),
        submission_guard: guard,
        fence_timeout_s: 0.3,
        abort_s: 0.3,
        ..DeviceConfig::default()
    })
    .unwrap();
    gpu.begin_cache_walk().unwrap();
    gpu
}

/// Runs two submissions and tidies everything up. Whether the run failed, whether the device
/// counts as lost, and what went back too early.
fn run(answer: Answer, mode: RunMode, stretch: u32) -> (bool, bool, u64) {
    let mut gpu = open(false);
    gpu.set_final_stretch(stretch);
    let a = gpu.create_buffer(4096).unwrap();
    let b = gpu.create_buffer(4096).unwrap();
    let copy = vec![Cmd::Copy {
        src: a,
        src_offset: 0,
        dst: b,
        dst_offset: 0,
        bytes: 4096,
    }];
    let work = gpu.record(&[copy.clone(), copy]).unwrap();
    if stretch > 0 {
        // Only what ran before has an expected end.
        gpu.run(&work, mode).unwrap();
    }
    let before = null_driver::given_back_too_early();
    null_driver::take_submissions(answer);
    let failed = gpu.run(&work, mode).is_err();
    let lost = gpu.is_lost();
    // Kernels that still run must not find other tables than they began with.
    assert_eq!(gpu.write_u32(a, 0, &[1]).is_err(), lost);
    gpu.free_recorded(work);
    gpu.destroy_buffer(a);
    gpu.destroy_buffer(b);
    drop(gpu);
    let early = null_driver::given_back_too_early() - before;
    // The next device starts with nothing under way.
    null_driver::take_submissions(Answer::Done);
    let mut gpu = open(false);
    let a = gpu.create_buffer(4096).unwrap();
    let work = gpu
        .record(&[vec![Cmd::Fill {
            buffer: a,
            offset: 0,
            bytes: 4096,
            value: 0,
        }]])
        .unwrap();
    gpu.run(&work, RunMode::Measured).unwrap();
    (failed, lost, early)
}

#[test]
fn nothing_goes_back_while_work_may_be_under_way() {
    let mut wrong = Vec::new();
    // Asking for the end instead of sleeping changes none of it.
    let modes = [
        (RunMode::Measured, 0),
        (RunMode::Measured, 5000),
        (RunMode::Batched, 0),
    ];
    for (mode, stretch) in modes {
        let done = run(Answer::Done, mode, stretch);
        assert_eq!(done, (false, false, 0), "{mode:?}");
        for answer in [Answer::RunsOut, Answer::WaitFails, Answer::Refused] {
            // One at a time, nothing is under way when the next is refused.
            if answer == Answer::Refused && mode == RunMode::Measured {
                continue;
            }
            let got = run(answer, mode, stretch);
            println!("{answer:?}, {mode:?}, {stretch}: failed, lost, too early {got:?}");
            if got != (true, true, 0) {
                wrong.push((answer, mode, got));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

unsafe extern "C" {
    fn atexit(f: extern "C" fn()) -> i32;
}

extern "C" fn report() {
    println!("too early: {}", null_driver::given_back_too_early());
}

/// The way of `moe serve`: the process ends inside the run, and nobody tidies up before.
#[test]
fn a_guarded_process_ends_before_anything_goes_back() {
    const CHILD: &str = "MOE_TEST_GUARDED_CHILD";
    if let Ok(answer) = std::env::var(CHILD) {
        // SAFETY: a plain function that lives as long as the process.
        unsafe { atexit(report) };
        moe_vk::audit::start_guarded(None, true).unwrap();
        let mut gpu = open(true);
        let a = gpu.create_buffer(4096).unwrap();
        let fill = vec![Cmd::Fill {
            buffer: a,
            offset: 0,
            bytes: 4096,
            value: 0,
        }];
        let work = gpu.record(&[fill.clone(), fill]).unwrap();
        println!("recorded");
        null_driver::take_submissions(if answer == "out" {
            Answer::RunsOut
        } else {
            Answer::WaitFails
        });
        let _ = gpu.run(&work, RunMode::Batched);
        println!("came back");
        gpu.free_recorded(work);
        drop(gpu);
        return;
    }
    for answer in ["out", "fails"] {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "a_guarded_process_ends_before_anything_goes_back",
                "--nocapture",
            ])
            .env(CHILD, answer)
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&out.stdout).into_owned()
            + &String::from_utf8_lossy(&out.stderr);
        println!("{answer}: {:?}\n{text}", out.status);
        assert_eq!(out.status.code(), Some(3), "{text}");
        assert!(
            text.contains("recorded") && text.contains("safety stop"),
            "{text}"
        );
        assert!(text.contains("too early: 0"), "{text}");
        assert!(
            !text.contains("came back") && !text.contains("device_closed"),
            "{text}"
        );
    }
}
