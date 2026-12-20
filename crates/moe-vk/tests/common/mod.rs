//! Helper shared by the device tests: opening a device or skipping. Test
//! data comes from `moe_vk::synth` (different values per binding).

#![allow(dead_code, unused_imports)]

pub use moe_vk::synth::{Rng, random_matrix, random_vec};
use moe_vk::{DeviceConfig, Gpu, Kernels};

/// Opens the default device, or prints why the test is skipped.
pub fn gpu(test: &str) -> Option<(Gpu, Kernels)> {
    let gpu = match Gpu::new(DeviceConfig::default()) {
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
