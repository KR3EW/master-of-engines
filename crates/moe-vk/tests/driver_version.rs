//! The driver is asked for its version, and the device profile refuses one it was not checked with
//! before anything is loaded. No device needed: the driver that computes nothing says it is Mesa
//! 26.3.3, which is prepared and not accepted.

use moe_vk::backend::{VkBackend, VkOptions};
use moe_vk::device::{WALK_DEVICES, WalkDevice, WalkIdentity, in_use};
use moe_vk::null_driver;

const KEYS: &str = include_str!("../../moe-cli/src/radeon-8060s.keys");
const ACCESS: &str = include_str!("../../moe-cli/src/radeon-8060s.access");

#[test]
fn a_prepared_version_is_refused_by_name() {
    null_driver::enable(WalkIdentity {
        driver_info: "Mesa 26.3.3",
        ..WALK_DEVICES[0]
    });
    let caps = in_use().unwrap();
    assert_eq!(caps.device_name, WALK_DEVICES[0].device_name);
    let driver = caps.driver();
    assert_eq!((&*driver.name, &*driver.info), ("radv", "Mesa 26.3.3"));
    // 16 bytes in hex.
    assert_eq!(driver.build.len(), 32);
    assert!(driver.build.chars().all(|c| c.is_ascii_hexdigit()));

    let mut options = VkOptions {
        stand_ins: Some(ACCESS),
        ..VkOptions::default()
    };
    options.device.cache_walk = Some(WalkDevice::This);
    // There is no model here: the driver is looked at first.
    let nowhere = std::path::Path::new("no-model-here");
    let Err(refused) = VkBackend::open_replay(nowhere, options, Some(KEYS)) else {
        panic!("opened");
    };
    let said = refused.to_string();
    for part in ["Mesa 26.3.3", "still missing", "Checked: radv Mesa 26.3.2"] {
        assert!(said.contains(part), "{said}");
    }
}
