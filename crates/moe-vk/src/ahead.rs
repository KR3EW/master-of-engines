//! Kernels translated by the driver while the weights are loaded.
//!
//! The driver turns SPIR-V into code of the device when a pipeline is made, on the processor
//! and one after the other, at the first use of each kernel. Here some threads make the same
//! pipelines earlier and throw them away; the pipeline cache of the device keeps the code. The
//! pipeline a pass runs is made as ever, from the same verified words, and finds it there.
//! Nothing is submitted, so nothing counts as evidence for a kernel.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread::JoinHandle;
use std::time::Instant;

use ash::{Device, vk};

/// Most threads: the load needs the others.
const THREADS: usize = 8;

pub(crate) struct Ahead {
    stop: Arc<AtomicBool>,
    made: Arc<AtomicUsize>,
    threads: Vec<JoinHandle<()>>,
}

/// What [`crate::Gpu::finish_ahead`] tells.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AheadReport {
    /// Kernels the driver translated ahead of their use.
    pub made: usize,
    /// Seconds the load waited for the last ones.
    pub wait_s: f64,
}

/// Makes one pipeline and gives it back at once. Errors are left to the use of the kernel,
/// which names it.
fn translate(
    device: &Device,
    layout: vk::PipelineLayout,
    cache: vk::PipelineCache,
    spirv: &[u32],
) -> bool {
    // SAFETY: `spirv` is a complete module (its checksum was verified); device, layout and
    // cache live until `Ahead::finish`, which joins the threads. Making pipelines needs no
    // synchronisation with other uses of the device, and the cache synchronises itself.
    unsafe {
        let info = vk::ShaderModuleCreateInfo::default().code(spirv);
        let Ok(module) = device.create_shader_module(&info, None) else {
            return false;
        };
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout)];
        let made = device.create_compute_pipelines(cache, &info, None);
        device.destroy_shader_module(module, None);
        let ok = made.is_ok();
        for pipeline in made.unwrap_or_else(|(some, _)| some) {
            device.destroy_pipeline(pipeline, None);
        }
        ok
    }
}

impl Ahead {
    pub(crate) fn start(
        device: &Device,
        layout: vk::PipelineLayout,
        cache: vk::PipelineCache,
        modules: Vec<Vec<u32>>,
    ) -> Ahead {
        let stop = Arc::new(AtomicBool::new(false));
        let made = Arc::new(AtomicUsize::new(0));
        let next = Arc::new(AtomicUsize::new(0));
        let modules = Arc::new(modules);
        let cores = std::thread::available_parallelism().map_or(2, usize::from);
        let threads = (0..(cores / 2).clamp(1, THREADS))
            .map(|_| {
                let (stop, made, next) = (stop.clone(), made.clone(), next.clone());
                let (device, modules) = (device.clone(), modules.clone());
                std::thread::spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        let at = next.fetch_add(1, Ordering::Relaxed);
                        let Some(spirv) = modules.get(at) else {
                            return;
                        };
                        if translate(&device, layout, cache, spirv) {
                            made.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        Ahead {
            stop,
            made,
            threads,
        }
    }

    /// Waits for the threads: until all kernels are done, or only for those at hand.
    pub(crate) fn finish(self, all: bool) -> AheadReport {
        let start = Instant::now();
        if !all {
            self.stop.store(true, Ordering::Relaxed);
        }
        for thread in self.threads {
            // A thread that panicked made less than it could; the use of a kernel makes up.
            let _ = thread.join();
        }
        AheadReport {
            made: self.made.load(Ordering::Relaxed),
            wait_s: start.elapsed().as_secs_f64(),
        }
    }
}
