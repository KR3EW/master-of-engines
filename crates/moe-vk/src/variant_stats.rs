//! What the driver reports about a compiled kernel
//! (`VK_KHR_pipeline_executable_properties`): instruction count, registers,
//! scratch memory, and optionally the internal representations (for example
//! the machine code as text).
//!
//! This opens its own small Vulkan device with the extension enabled, next
//! to the measuring [`crate::Gpu`], builds every kernel once more with the
//! statistics flag and reads the values back. Without the extension the
//! probe returns `None` and the search runs without these numbers.

use crate::error::{Error, Result, vk_err};
use ash::{Entry, vk};
use serde_json::{Value, json};
use std::ffi::{CStr, c_char};

fn cstr(raw: &[c_char]) -> String {
    // SAFETY: Vulkan guarantees these fixed-size name arrays are NUL-terminated.
    unsafe { CStr::from_ptr(raw.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// One statistic of one executable.
#[derive(Debug, Clone, PartialEq)]
pub struct Stat {
    /// Name as the driver reports it.
    pub name: String,
    /// Value (booleans as 0/1).
    pub value: f64,
}

/// Statistics and representations of one pipeline.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PipelineReport {
    /// Statistics of every executable (compute pipelines have one).
    pub stats: Vec<Stat>,
    /// Internal representations: name and text.
    pub representations: Vec<(String, String)>,
}

impl PipelineReport {
    /// The statistics as a JSON object (name to value).
    pub fn stats_json(&self) -> Value {
        let mut m = serde_json::Map::new();
        for s in &self.stats {
            m.insert(s.name.clone(), json!(s.value));
        }
        Value::Object(m)
    }
}

/// A device for pipeline statistics.
pub struct StatsDevice {
    _entry: Entry,
    instance: ash::Instance,
    device: ash::Device,
    ext: ash::khr::pipeline_executable_properties::Device,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    /// Whether internal representations are captured as well.
    pub representations: bool,
}

impl StatsDevice {
    /// Opens the device with index `index` (or the first non-CPU device) if
    /// it offers the extension; `Ok(None)` if it does not.
    pub fn open(index: Option<usize>, representations: bool) -> Result<Option<StatsDevice>> {
        // SAFETY: loading the system Vulkan loader.
        let entry = unsafe {
            match std::env::var("MOE_VULKAN_LIB") {
                Ok(p) => Entry::load_from(p),
                Err(_) => Entry::load().or_else(|e| {
                    for p in [
                        "/opt/homebrew/lib/libvulkan.dylib",
                        "/usr/local/lib/libvulkan.dylib",
                    ] {
                        if std::path::Path::new(p).exists() {
                            return Entry::load_from(p);
                        }
                    }
                    Err(e)
                }),
            }
        }
        .map_err(|e| Error::Loader(e.to_string()))?;
        // SAFETY: plain query on a loaded entry.
        let exts = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(vk_err("instance extensions"))?;
        let portability = exts
            .iter()
            .any(|e| cstr(&e.extension_name) == "VK_KHR_portability_enumeration");
        let mut names: Vec<*const c_char> = Vec::new();
        let mut flags = vk::InstanceCreateFlags::empty();
        if portability {
            names.push(c"VK_KHR_portability_enumeration".as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"moe-vk-stats")
            .api_version(vk::make_api_version(0, 1, 2, 0));
        let ci = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&names)
            .flags(flags);
        // SAFETY: `ci` and everything it points to outlive the call.
        let instance =
            unsafe { entry.create_instance(&ci, None) }.map_err(vk_err("create instance"))?;
        let close = |instance: &ash::Instance| {
            // SAFETY: nothing created from the instance is alive on this path.
            unsafe { instance.destroy_instance(None) }
        };
        // SAFETY: read-only queries.
        let pds = match unsafe { instance.enumerate_physical_devices() } {
            Ok(p) if !p.is_empty() => p,
            _ => {
                close(&instance);
                return Ok(None);
            }
        };
        let pd = match index {
            Some(i) => match pds.get(i) {
                Some(p) => *p,
                None => {
                    close(&instance);
                    return Ok(None);
                }
            },
            None => pds
                .iter()
                .copied()
                .find(|pd| {
                    // SAFETY: handle from the enumeration above.
                    unsafe { instance.get_physical_device_properties(*pd) }.device_type
                        != vk::PhysicalDeviceType::CPU
                })
                .unwrap_or(pds[0]),
        };
        // SAFETY: read-only queries on a valid physical device.
        let (dexts, qf) = unsafe {
            (
                instance.enumerate_device_extension_properties(pd),
                instance.get_physical_device_queue_family_properties(pd),
            )
        };
        let dexts = match dexts {
            Ok(d) => d,
            Err(_) => {
                close(&instance);
                return Ok(None);
            }
        };
        let has = |n: &str| dexts.iter().any(|e| cstr(&e.extension_name) == n);
        let Some(qfi) = qf
            .iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
        else {
            close(&instance);
            return Ok(None);
        };
        if !has("VK_KHR_pipeline_executable_properties") {
            close(&instance);
            return Ok(None);
        }
        let mut dnames: Vec<*const c_char> =
            vec![c"VK_KHR_pipeline_executable_properties".as_ptr()];
        if has("VK_KHR_portability_subset") {
            dnames.push(c"VK_KHR_portability_subset".as_ptr());
        }
        let mut feat = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
            .pipeline_executable_info(true);
        let prio = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(qfi as u32)
            .queue_priorities(&prio)];
        let dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_extension_names(&dnames)
            .push_next(&mut feat);
        // SAFETY: create-info structures outlive the call.
        let device = match unsafe { instance.create_device(pd, &dci, None) } {
            Ok(d) => d,
            Err(e) => {
                close(&instance);
                return Err(vk_err("create statistics device")(e));
            }
        };
        let ext = ash::khr::pipeline_executable_properties::Device::new(&instance, &device);
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..crate::device::BINDINGS as u32)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        // SAFETY: plain object creation on a live device; on failure the
        // device and instance are destroyed.
        let made = unsafe {
            device
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .and_then(|dsl| {
                    let pcr = [vk::PushConstantRange::default()
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                        .offset(0)
                        .size((crate::device::PC_WORDS * 4) as u32)];
                    let dsls = [dsl];
                    device
                        .create_pipeline_layout(
                            &vk::PipelineLayoutCreateInfo::default()
                                .set_layouts(&dsls)
                                .push_constant_ranges(&pcr),
                            None,
                        )
                        .map(|l| (dsl, l))
                })
        };
        match made {
            Ok((dsl, layout)) => Ok(Some(StatsDevice {
                _entry: entry,
                instance,
                device,
                ext,
                dsl,
                layout,
                representations,
            })),
            Err(e) => {
                // SAFETY: nothing else was created from the device.
                unsafe {
                    device.destroy_device(None);
                    instance.destroy_instance(None);
                }
                Err(vk_err("statistics layout")(e))
            }
        }
    }

    /// Builds `spirv` with the statistics flag and reads its report.
    pub fn report(&self, spirv: &[u32]) -> Result<PipelineReport> {
        let mut flags = vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        if self.representations {
            flags |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
        }
        // SAFETY: module, pipeline and all create-infos are owned here and
        // destroyed before returning; the queries read into buffers sized by
        // the driver's own answers.
        unsafe {
            let module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                .map_err(vk_err("statistics shader module"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let ci = [vk::ComputePipelineCreateInfo::default()
                .flags(flags)
                .stage(stage)
                .layout(self.layout)];
            let r = self
                .device
                .create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            self.device.destroy_shader_module(module, None);
            let pipe = r.map_err(|(_, e)| vk_err("statistics pipeline")(e))?[0];
            let out = self.read(pipe);
            self.device.destroy_pipeline(pipe, None);
            out
        }
    }

    /// # Safety
    /// `pipe` must be a live pipeline of this device built with the
    /// statistics flag.
    unsafe fn read(&self, pipe: vk::Pipeline) -> Result<PipelineReport> {
        let mut rep = PipelineReport::default();
        // SAFETY: see the caller.
        let execs = unsafe {
            self.ext
                .get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipe))
        }
        .map_err(vk_err("executable properties"))?;
        for i in 0..execs.len() as u32 {
            let info = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipe)
                .executable_index(i);
            // SAFETY: valid executable index of a live pipeline.
            let stats = unsafe { self.ext.get_pipeline_executable_statistics(&info) }
                .map_err(vk_err("executable statistics"))?;
            for s in stats {
                // SAFETY: the union member read is the one `format` names.
                let value = unsafe {
                    match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => f64::from(s.value.b32),
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64 as f64,
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64 as f64,
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => s.value.f64,
                        _ => f64::NAN,
                    }
                };
                rep.stats.push(Stat {
                    name: cstr(&s.name),
                    value,
                });
            }
            if self.representations {
                let f = self
                    .ext
                    .fp()
                    .get_pipeline_executable_internal_representations_khr;
                let mut count = 0u32;
                // SAFETY: two-call idiom: count first, then sizes, then data
                // into buffers of exactly those sizes.
                unsafe {
                    let r = f(
                        self.device.handle(),
                        &info,
                        &mut count,
                        std::ptr::null_mut(),
                    );
                    if r != vk::Result::SUCCESS {
                        continue;
                    }
                    let mut reps = vec![
                        vk::PipelineExecutableInternalRepresentationKHR::default();
                        count as usize
                    ];
                    let r = f(self.device.handle(), &info, &mut count, reps.as_mut_ptr());
                    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
                        continue;
                    }
                    let mut bufs: Vec<Vec<u8>> =
                        reps.iter().map(|x| vec![0u8; x.data_size]).collect();
                    for (x, b) in reps.iter_mut().zip(bufs.iter_mut()) {
                        x.p_data = b.as_mut_ptr().cast();
                    }
                    let r = f(self.device.handle(), &info, &mut count, reps.as_mut_ptr());
                    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
                        continue;
                    }
                    for (x, b) in reps.iter().zip(&bufs) {
                        if x.is_text == vk::TRUE {
                            let n = b.iter().position(|c| *c == 0).unwrap_or(b.len());
                            rep.representations.push((
                                cstr(&x.name),
                                String::from_utf8_lossy(&b[..n]).into_owned(),
                            ));
                        }
                    }
                }
            }
        }
        Ok(rep)
    }
}

impl Drop for StatsDevice {
    fn drop(&mut self) {
        // SAFETY: orderly teardown of objects owned here; no work was submitted.
        unsafe {
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.dsl, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
