//! The limits hold for every submission, also where a whole pass is handed over at once. No device
//! needed: the driver that computes nothing takes the time it is told.

use moe_vk::device::{Cmd, RunMode, WALK_DEVICES, WalkDevice};
use moe_vk::null_driver;
use moe_vk::{DeviceConfig, Error, Gpu};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// The driver is one for the process.
static ONE: Mutex<()> = Mutex::new(());

struct Ran {
    result: Result<(), Error>,
    lost: bool,
    early: u64,
    seconds: f64,
    submissions: u64,
}

/// Hands over submissions that take these milliseconds, in one batch, and tidies up.
fn run(times: &[u64], abort_s: f64, fence_timeout_s: f64) -> Ran {
    let _one: MutexGuard<()> = ONE.lock().unwrap_or_else(|e| e.into_inner());
    null_driver::enable(WALK_DEVICES[0]);
    let mut gpu = Gpu::new(DeviceConfig {
        cache_walk: Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap()),
        submission_guard: false,
        abort_s,
        fence_timeout_s,
        ..DeviceConfig::default()
    })
    .unwrap();
    gpu.begin_cache_walk().unwrap();
    let a = gpu.create_buffer(4096).unwrap();
    let fill = vec![Cmd::Fill {
        buffer: a,
        offset: 0,
        bytes: 4096,
        value: 0,
    }];
    let work = gpu.record(&vec![fill; times.len()]).unwrap();
    let times: Vec<Duration> = times.iter().map(|ms| Duration::from_millis(*ms)).collect();
    null_driver::take_times(&times);
    let before = null_driver::given_back_too_early();
    let start = Instant::now();
    let result = gpu.run(&work, RunMode::Batched).map(|_| ());
    let seconds = start.elapsed().as_secs_f64();
    let lost = gpu.is_lost();
    let submissions = gpu.counters.submissions;
    gpu.free_recorded(work);
    gpu.destroy_buffer(a);
    Ran {
        result,
        lost,
        early: null_driver::given_back_too_early() - before,
        seconds,
        submissions,
    }
}

/// Four healthy submissions that together take longer than one may.
#[test]
fn a_long_pass_of_short_submissions_is_no_lost_device() {
    let r = run(&[150; 4], 0.4, 0.4);
    assert!(r.result.is_ok() && !r.lost, "{:?}", r.result);
    assert!(r.seconds >= 0.6);
}

/// One submission over the limit among short ones: the average says nothing about it.
#[test]
fn one_long_submission_in_a_pass_is_a_safety_stop() {
    let r = run(&[1, 1, 400, 1, 1, 1], 0.2, 5.0);
    match r.result {
        Err(Error::SafetyStop { seconds, limit }) => {
            assert!(seconds >= 0.35 && limit == 0.2, "{seconds}");
        }
        other => panic!("{other:?}"),
    }
    // The ones behind it were on their way: all have ended before anything went back.
    assert_eq!((r.lost, r.early, r.submissions), (false, 0, 6));
}

/// A submission that does not end ends the wait, however many follow.
#[test]
fn a_submission_that_hangs_is_a_lost_device() {
    let r = run(&[1, 60_000, 1, 1, 1, 1], 0.2, 0.3);
    assert!(r.result.unwrap_err().is_device_lost());
    assert!(r.lost && r.early == 0);
    assert!(r.seconds < 5.0, "{}", r.seconds);
}
