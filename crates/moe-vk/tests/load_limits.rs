//! The abort limit per submission belongs to the caller: loading a model runs
//! its upload submissions under it and leaves it as it was, also when the
//! load fails.

mod backend_support;

use backend_support::Checkpoint;
use moe_vk::arena::UploadMode;
use moe_vk::model::{DeviceModel, LoadOptions, Precision};
use moe_vk::{DeviceConfig, Error, Gpu, Kernels};

/// Largest buffer the tiny test model needs of a device.
const MIN_BUFFER_BYTES: u64 = 64 << 20;

/// A device with the configuration `cfg` and a kernel compiler, or `None`
/// with a note.
fn device(test: &str, cfg: DeviceConfig) -> Option<(Gpu, Kernels)> {
    let gpu = match Gpu::new(cfg) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP {test}: no usable Vulkan device ({e})");
            return None;
        }
    };
    let given = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty());
    let cache = given
        .clone()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("moe-vk-test-cache"));
    let kernels = Kernels::new(Some(cache));
    if !kernels.compiler.glslc_available() && given.is_none() {
        eprintln!("SKIP {test}: no `glslc` (install shaderc) and no MOE_VK_CACHE_DIR");
        return None;
    }
    Some((gpu, kernels))
}

/// The load with upload submissions (the device copies every piece from a
/// staging buffer into the arena).
fn options() -> LoadOptions {
    LoadOptions {
        precision: Precision::exact(),
        upload: UploadMode::GpuCopy,
        ..LoadOptions::default()
    }
}

/// A device opened with an abort limit no submission can keep: the first
/// upload submission of a load must stop it. A load that raised the limit
/// for its uploads would go through.
#[test]
fn an_upload_submission_over_the_abort_limit_stops_the_load() {
    let test = "an_upload_submission_over_the_abort_limit_stops_the_load";
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    let cfg = DeviceConfig {
        abort_s: 0.0,
        ..DeviceConfig::for_test(MIN_BUFFER_BYTES)
    };
    let Some((mut gpu, mut kernels)) = device(test, cfg) else {
        return;
    };
    let budget = gpu.config().budget_s;
    assert_eq!(gpu.config().abort_s, 0.0);
    let submitted = gpu.counters.submissions;
    match DeviceModel::load(&mut gpu, &mut kernels, &dir, &options()) {
        Err(Error::SafetyStop { limit, .. }) => assert_eq!(limit, 0.0),
        Err(other) => panic!("unexpected error: {other}"),
        Ok(_) => panic!("the load went through although no submission keeps the limit"),
    }
    // It stopped at its first submission, and the limits are the caller's.
    assert_eq!(gpu.counters.submissions, submitted + 1);
    assert_eq!(gpu.config().abort_s, 0.0, "after a failed load");
    assert_eq!(gpu.config().budget_s, budget);
    // A second attempt on the same device is stopped the same way.
    assert!(matches!(
        DeviceModel::load(&mut gpu, &mut kernels, &dir, &options()),
        Err(Error::SafetyStop { .. })
    ));
    assert_eq!(gpu.config().abort_s, 0.0);
}

/// A load that goes through leaves the limits as the caller set them, whether
/// they came with the configuration or were set afterwards, and none of its
/// submissions took longer than the limit.
#[test]
fn a_load_leaves_the_limits_of_the_caller() {
    let test = "a_load_leaves_the_limits_of_the_caller";
    let Some(dir) = Checkpoint::Tiny.dir() else {
        return;
    };
    let Some((mut gpu, mut kernels)) = device(test, DeviceConfig::for_test(MIN_BUFFER_BYTES))
    else {
        return;
    };
    let (budget, abort) = (gpu.config().budget_s, gpu.config().abort_s);
    let model = DeviceModel::load(&mut gpu, &mut kernels, &dir, &options()).unwrap();
    assert!(gpu.counters.submissions > 0, "the upload used submissions");
    assert_eq!(
        (gpu.config().budget_s, gpu.config().abort_s),
        (budget, abort)
    );
    assert!(gpu.counters.longest_submission_s <= abort);
    model.free(&mut gpu);
    // Limits set after the device was opened.
    gpu.set_limits(0.5 * budget, 0.75 * abort);
    let model = DeviceModel::load(&mut gpu, &mut kernels, &dir, &options()).unwrap();
    assert_eq!(
        (gpu.config().budget_s, gpu.config().abort_s),
        (0.5 * budget, 0.75 * abort)
    );
    model.free(&mut gpu);
}
