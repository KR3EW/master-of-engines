//! Kernels translated ahead of their use: every one is made and given back, a device can go
//! away in the middle, and a kernel used later is made as ever. No device needed.

use moe_vk::compile::Compiler;
use moe_vk::device::{WALK_DEVICES, WalkDevice};
use moe_vk::{DeviceConfig, Gpu, null_driver};

fn gpu() -> Gpu {
    null_driver::enable(WALK_DEVICES[0]);
    let mut gpu = Gpu::new(DeviceConfig {
        cache_walk: Some(WalkDevice::from_name(WALK_DEVICES[0].name).unwrap()),
        ..DeviceConfig::default()
    })
    .unwrap();
    gpu.begin_cache_walk().unwrap();
    gpu
}

/// Kernels that do nothing.
fn modules(n: usize) -> Vec<Vec<u32>> {
    let mut compiler = Compiler::new(None);
    compiler.record_sources();
    (0..n)
        .map(|i| compiler.spirv(&format!("// {i}")).unwrap())
        .collect()
}

#[test]
fn all_modules_are_translated_before_the_first_use() {
    let mut gpu = gpu();
    let modules = modules(300);
    gpu.make_ahead(modules.clone());
    let report = gpu.finish_ahead(true);
    assert_eq!(report.made, 300);
    // Nothing counts as a pipeline of the device yet, and each is made at its use.
    let before = gpu.pipeline_count();
    let first = gpu.pipeline("one", &modules[0]).unwrap();
    assert_eq!(gpu.pipeline("one", &modules[0]).unwrap(), first);
    assert_eq!(gpu.pipeline_count(), before + 1);
    assert_eq!(gpu.finish_ahead(true).made, 0);
}

#[test]
fn a_device_can_go_away_meanwhile() {
    let modules = modules(2000);
    for _ in 0..20 {
        let mut gpu = gpu();
        gpu.make_ahead(modules.clone());
    }
}
