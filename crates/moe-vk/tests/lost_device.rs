//! A segment whose binding is not known to be done: after a wait that ran out, or failed for lack
//! of memory, the device may still be working. Nothing it could use is given back any more. No
//! device needed: the driver that computes nothing counts what it gets back too early.

use moe_vk::device::sparse::SegmentPart;
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::null_driver::{self, Answer};
use moe_vk::{DeviceConfig, Gpu};

#[test]
fn nothing_goes_back_to_a_device_that_may_still_bind() {
    null_driver::enable(WALK_DEVICES[0]);
    for (answer, drops) in [
        (Answer::RunsOut, false),
        (Answer::WaitFails, false),
        (Answer::RunsOut, true),
        (Answer::WaitFails, true),
    ] {
        null_driver::take_submissions(Answer::Done);
        let mut gpu = Gpu::new(DeviceConfig {
            cache_walk: Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap()),
            sparse_buffers: true,
            ..DeviceConfig::default()
        })
        .unwrap();
        gpu.begin_cache_walk().unwrap();
        let a = gpu.create_buffer(4096).unwrap();
        let (grown, _) = gpu.create_sparse_buffer(1 << 20).unwrap();
        let part = |n: u64| SegmentPart {
            buffer: grown,
            offset: n << 16,
            bytes: 1 << 16,
        };
        let job = gpu.start_segment(&[part(0)]).unwrap();
        let (segment, _) = gpu.finish_segment(job).unwrap();
        let mut before = null_driver::given_back_too_early();
        null_driver::take_submissions(answer);
        if drops {
            let e = gpu.drop_segment(segment).unwrap_err();
            assert!(e.is_device_lost() && !e.is_memory_refused(), "{e}");
        } else {
            let extra = gpu.create_buffer(4096).unwrap();
            let job = gpu.start_segment(&[part(1)]).unwrap();
            while !job.is_done() {
                std::thread::yield_now();
            }
            // The count works: nobody has been told yet that the wait gave up.
            gpu.destroy_buffer(extra);
            let counted = null_driver::given_back_too_early();
            assert!(counted > before, "{answer:?}");
            before = counted;
            // No answer of a driver that is short of memory: nobody may go on with this device.
            let e = gpu.finish_segment(job).unwrap_err();
            assert!(e.is_device_lost() && !e.is_memory_refused(), "{e}");
        }
        assert!(gpu.is_lost(), "{answer:?}, drops {drops}");
        assert!(gpu.start_segment(&[part(2)]).is_err());
        gpu.destroy_buffer(a);
        gpu.destroy_buffer(grown);
        drop(gpu);
        assert_eq!(
            null_driver::given_back_too_early(),
            before,
            "{answer:?}, drops {drops}"
        );
    }
}
