//! Memory for conversations on a device that was lost while it took some: a fault, not the answer
//! that there is no room. No device needed.
//!
//! Needs `MOE_TINY_MODEL_DIR`; skips otherwise.

use moe_core::Backend;
use moe_vk::backend::memory::GrowOptions;
use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::null_driver::{self, Answer};

#[test]
fn a_lost_device_is_not_a_full_one() {
    let Some(dir) = std::env::var_os("MOE_TINY_MODEL_DIR") else {
        eprintln!("SKIP: MOE_TINY_MODEL_DIR is not set");
        return;
    };
    null_driver::enable(WALK_DEVICES[0]);
    let mut options = VkOptions {
        max_context: 65_536,
        device: moe_vk::DeviceConfig::for_test(64 << 20),
        grow: Some(GrowOptions {
            tokens: 65_536,
            host_reserve: 0,
            host_floor: 0,
            classes: vec![24_576, 65_536],
            segment_pages: 64,
            idle_release: None,
            draft_window: None,
            machine: Some((8u64 << 30).into()),
        }),
        ..VkOptions::default()
    };
    options.device.sparse_buffers = true;
    options.device.cache_walk = Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap());
    let mut vk = VkBackend::open(std::path::Path::new(&dir), options).unwrap();
    // A driver without memory for more answers, and everything goes on.
    null_driver::let_memory_run_out_after(0);
    let refused = vk.make_room(40_000);
    null_driver::let_memory_run_out_after(u64::MAX);
    assert!(matches!(refused, Ok(false)), "{refused:?}");
    assert!(!vk.gpu().is_lost());
    // The wait for a binding fails, for lack of memory as well: nobody knows when it ends.
    null_driver::take_submissions(Answer::WaitFails);
    let lost = vk.make_room(40_000);
    assert!(vk.gpu().is_lost());
    assert!(
        matches!(&lost, Err(e) if e.is_device_lost()),
        "the device is lost, the answer {lost:?}"
    );
}
