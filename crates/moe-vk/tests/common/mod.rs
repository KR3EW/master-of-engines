//! Helper shared by the device tests: opening a device or skipping. Test
//! data comes from `moe_vk::synth` (different values per binding).

#![allow(dead_code, unused_imports)]

pub use moe_vk::synth::{Rng, random_matrix, random_vec};
use moe_vk::{DeviceConfig, Gpu, Kernels};

/// Largest buffer the tests with small shapes (synthetic tensors, the tiny
/// test models) need of a device; real models need
/// [`moe_vk::device::MIN_BUFFER_BYTES`].
pub const SMALL_SHAPES_MIN_BUFFER_BYTES: u64 = 64 << 20;

/// Whether time limits mean something on this device: not on a device that
/// is a CPU (software Vulkan), where every submission takes far longer.
/// Tests check their results everywhere and their timings only where this
/// holds.
pub fn timings_count(gpu: &Gpu) -> bool {
    gpu.caps().device_type != "CPU"
}

/// Opens the default device for a test with small shapes, or prints why the
/// test is skipped.
pub fn gpu(test: &str) -> Option<(Gpu, Kernels)> {
    gpu_with(test, DeviceConfig::for_test(SMALL_SHAPES_MIN_BUFFER_BYTES))
}

/// Like [`gpu`], for kernels that load and store 16-bit values of a buffer one by one.
pub fn gpu_with_halves(test: &str) -> Option<(Gpu, Kernels)> {
    let mut cfg = DeviceConfig::for_test(SMALL_SHAPES_MIN_BUFFER_BYTES);
    cfg.half_buffers = true;
    gpu_with(test, cfg)
}

/// Like [`gpu`], for kernels that compute with 16-bit floats, with or without matrix
/// instructions: a device allows them only if it was opened for them.
pub fn gpu_with_float16(test: &str) -> Option<(Gpu, Kernels)> {
    let mut cfg = DeviceConfig::for_test(SMALL_SHAPES_MIN_BUFFER_BYTES);
    cfg.cooperative = true;
    gpu_with(test, cfg)
}

/// Like [`gpu`], for kernels with packed integer dot products.
pub fn gpu_with_integer_dot(test: &str) -> Option<(Gpu, Kernels)> {
    let mut cfg = DeviceConfig::for_test(SMALL_SHAPES_MIN_BUFFER_BYTES);
    cfg.integer_dot = true;
    gpu_with(test, cfg)
}

/// Like [`gpu`], with the device configuration `cfg`.
pub fn gpu_with(test: &str, cfg: DeviceConfig) -> Option<(Gpu, Kernels)> {
    let gpu = match Gpu::new(cfg) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP {test}: no usable Vulkan device ({e})");
            return None;
        }
    };
    let given = std::env::var_os("MOE_VK_CACHE_DIR").filter(|d| !d.is_empty());
    let dir = given
        .clone()
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("moe-vk-test-cache"));
    let kernels = Kernels::new(Some(dir));
    if !kernels.compiler.glslc_available() && given.is_none() {
        eprintln!("SKIP {test}: no `glslc` (install shaderc) and no MOE_VK_CACHE_DIR");
        return None;
    }
    Some((gpu, kernels))
}
