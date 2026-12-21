//! A device for the FP16 family (cooperative matrices): the extension and
//! its features enabled, pipeline statistics and the driver's internal
//! representations when the driver offers them, pipelines and descriptor
//! sets kept per kernel and buffer set, one submission per call with the
//! abort rule of the search, and a memory ledger.

use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::time::Instant;

use ash::vk;

use crate::error::{Error, Result};

/// Bindings of a kernel of the family (0..5).
pub const F16_BINDINGS: usize = 5;

fn vk_err(what: &'static str) -> impl Fn(vk::Result) -> Error {
    move |r| Error::Vk {
        what,
        code: format!("{r:?}"),
    }
}

fn cstr(chars: &[c_char]) -> String {
    // SAFETY: Vulkan strings are NUL-terminated within their fixed arrays.
    unsafe { CStr::from_ptr(chars.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn load_entry() -> Result<ash::Entry> {
    // SAFETY: loading the system Vulkan loader; its initialisers are trusted.
    unsafe {
        if let Ok(path) = std::env::var("MOE_VULKAN_LIB") {
            return ash::Entry::load_from(path).map_err(|e| Error::Loader(e.to_string()));
        }
        let first = ash::Entry::load();
        if let Ok(e) = first {
            return Ok(e);
        }
        for path in [
            "/opt/homebrew/lib/libvulkan.dylib",
            "/usr/local/lib/libvulkan.dylib",
        ] {
            if std::path::Path::new(path).exists()
                && let Ok(e) = ash::Entry::load_from(path)
            {
                return Ok(e);
            }
        }
        first.map_err(|e| Error::Loader(e.to_string()))
    }
}

/// One dispatch of a submission.
#[derive(Debug, Clone, PartialEq)]
pub struct F16Dispatch {
    /// Pipeline index ([`F16Device::pipeline`]).
    pub pipeline: usize,
    /// Buffer indices of bindings 0..5.
    pub buffers: [usize; F16_BINDINGS],
    /// Push constants.
    pub pc: [u32; 16],
    /// Workgroup counts.
    pub grid: [u32; 3],
}

/// Statistics and representations of one pipeline (as the driver names
/// them).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct F16Report {
    /// Statistics: name and value.
    pub stats: Vec<(String, f64)>,
    /// Representations: name and text.
    pub representations: Vec<(String, String)>,
}

struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
}

/// The device.
pub struct F16Device {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    dpool: vk::DescriptorPool,
    mem_type: u32,
    bufs: Vec<Option<Buf>>,
    pipes: Vec<vk::Pipeline>,
    reports: Vec<Option<F16Report>>,
    ids: HashMap<String, usize>,
    sets: HashMap<[usize; F16_BINDINGS], vk::DescriptorSet>,
    exec: Option<ash::khr::pipeline_executable_properties::Device>,
    representations: bool,
    subgroup_control: bool,
    /// Device name.
    pub name: String,
    /// Upper limit of all buffers together.
    pub limit: u64,
    /// Upper limit of one buffer (exclusive).
    pub per_buffer: u64,
    /// Bytes held.
    pub held: u64,
    /// Highest value of `held`.
    pub peak: u64,
    /// A submission above this many seconds is a safety stop.
    pub abort_s: f64,
    /// Longest submission so far.
    pub longest_s: f64,
    /// Submissions so far.
    pub submissions: u64,
}

// SAFETY: every Vulkan object is owned by this value and used through
// `&mut self` only; the raw pointers are host mappings of owned memory.
unsafe impl Send for F16Device {}

impl F16Device {
    /// Opens device `index` (or `MOE_VK_DEVICE`, default 0) if it offers
    /// cooperative matrices with FP16 inputs and FP32 sums; `Ok(None)` if
    /// it does not. With `stats` pipeline statistics are captured, with
    /// `representations` also the driver's internal representations.
    pub fn open(
        index: Option<usize>,
        stats: bool,
        representations: bool,
    ) -> Result<Option<F16Device>> {
        let support = crate::prefill::coop::probe()?;
        if !support.usable() {
            return Ok(None);
        }
        let entry = load_entry()?;
        // SAFETY: plain query on a loaded entry.
        let iexts = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(vk_err("instance extensions"))?;
        let portability = iexts
            .iter()
            .any(|e| cstr(&e.extension_name) == "VK_KHR_portability_enumeration");
        let mut inames: Vec<*const c_char> = Vec::new();
        let mut flags = vk::InstanceCreateFlags::empty();
        if portability {
            inames.push(c"VK_KHR_portability_enumeration".as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"moe-vk-f16")
            .api_version(vk::make_api_version(0, 1, 3, 0));
        let ci = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&inames)
            .flags(flags);
        // SAFETY: `ci` and everything it points to outlive the call.
        let instance =
            unsafe { entry.create_instance(&ci, None) }.map_err(vk_err("create instance"))?;
        match Self::build(entry, instance, index, stats, representations, support) {
            Ok(d) => Ok(Some(d)),
            Err((inst, e)) => {
                // SAFETY: nothing else was created from the instance.
                unsafe { inst.destroy_instance(None) };
                Err(e)
            }
        }
    }

    #[allow(clippy::result_large_err)]
    fn build(
        entry: ash::Entry,
        instance: ash::Instance,
        index: Option<usize>,
        stats: bool,
        representations: bool,
        support: crate::prefill::coop::CoopSupport,
    ) -> std::result::Result<F16Device, (ash::Instance, Error)> {
        // SAFETY: all create-info structures outlive the calls; on an error
        // the device is destroyed before the instance is handed back.
        unsafe {
            let pds = match instance.enumerate_physical_devices() {
                Ok(p) => p,
                Err(e) => return Err((instance, vk_err("devices")(e))),
            };
            let index = index
                .or_else(|| {
                    std::env::var("MOE_VK_DEVICE")
                        .ok()
                        .and_then(|v| v.parse().ok())
                })
                .unwrap_or(0);
            let Some(pd) = pds.get(index).copied() else {
                return Err((instance, Error::Missing("no Vulkan device".into())));
            };
            let props = instance.get_physical_device_properties(pd);
            let qf = instance.get_physical_device_queue_family_properties(pd);
            let Some(qfi) = qf
                .iter()
                .position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                return Err((instance, Error::Missing("no compute queue".into())));
            };
            let qfi = qfi as u32;
            let dev_exts = match instance.enumerate_device_extension_properties(pd) {
                Ok(e) => e,
                Err(e) => return Err((instance, vk_err("device extensions")(e))),
            };
            let has = |n: &str| dev_exts.iter().any(|e| cstr(&e.extension_name) == n);
            let mut names: Vec<*const c_char> = vec![c"VK_KHR_cooperative_matrix".as_ptr()];
            if has("VK_KHR_portability_subset") {
                names.push(c"VK_KHR_portability_subset".as_ptr());
            }
            let exec_ok = stats && has("VK_KHR_pipeline_executable_properties");
            if exec_ok {
                names.push(c"VK_KHR_pipeline_executable_properties".as_ptr());
            }
            let mut cmf =
                vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_float16(true)
                .vulkan_memory_model(support.memory_model)
                .vulkan_memory_model_device_scope(support.memory_model);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .subgroup_size_control(support.subgroup_size_control)
                .compute_full_subgroups(support.subgroup_size_control);
            let mut fexec = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                .pipeline_executable_info(true);
            let prio = [1.0f32];
            let qci = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qfi)
                .queue_priorities(&prio)];
            let mut dci = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qci)
                .enabled_extension_names(&names)
                .push_next(&mut cmf)
                .push_next(&mut f12)
                .push_next(&mut f13);
            if exec_ok {
                dci = dci.push_next(&mut fexec);
            }
            let device = match instance.create_device(pd, &dci, None) {
                Ok(d) => d,
                Err(e) => return Err((instance, vk_err("create device")(e))),
            };
            let mem = instance.get_physical_device_memory_properties(pd);
            let want =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let mem_type = (0..mem.memory_type_count)
                .filter(|i| mem.memory_types[*i as usize].property_flags.contains(want))
                .max_by_key(|i| {
                    let f = mem.memory_types[*i as usize].property_flags;
                    (
                        f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
                        std::cmp::Reverse(*i),
                    )
                });
            let parts = (|| -> Result<_> {
                let mem_type =
                    mem_type.ok_or_else(|| Error::Missing("no host-visible memory".into()))?;
                let queue = device.get_device_queue(qfi, 0);
                let pool = device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(qfi)
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                        None,
                    )
                    .map_err(vk_err("command pool"))?;
                let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..F16_BINDINGS as u32)
                    .map(|i| {
                        vk::DescriptorSetLayoutBinding::default()
                            .binding(i)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .descriptor_count(1)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    })
                    .collect();
                let dsl = device
                    .create_descriptor_set_layout(
                        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                        None,
                    )
                    .map_err(vk_err("set layout"))?;
                let pcr = [vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
                    .size(64)];
                let dsls = [dsl];
                let layout = device
                    .create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .set_layouts(&dsls)
                            .push_constant_ranges(&pcr),
                        None,
                    )
                    .map_err(vk_err("pipeline layout"))?;
                let sizes = [vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(F16_BINDINGS as u32 * 512)];
                let dpool = device
                    .create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .max_sets(512)
                            .pool_sizes(&sizes),
                        None,
                    )
                    .map_err(vk_err("descriptor pool"))?;
                Ok((mem_type, queue, pool, dsl, layout, dpool))
            })();
            match parts {
                Ok((mem_type, queue, pool, dsl, layout, dpool)) => {
                    let exec = exec_ok.then(|| {
                        ash::khr::pipeline_executable_properties::Device::new(&instance, &device)
                    });
                    Ok(F16Device {
                        _entry: entry,
                        instance,
                        device,
                        queue,
                        pool,
                        dsl,
                        layout,
                        dpool,
                        mem_type,
                        bufs: Vec::new(),
                        pipes: Vec::new(),
                        reports: Vec::new(),
                        ids: HashMap::new(),
                        sets: HashMap::new(),
                        exec,
                        representations: representations && exec_ok,
                        subgroup_control: support.subgroup_size_control,
                        name: cstr(&props.device_name),
                        limit: 12 << 30,
                        per_buffer: 4 << 30,
                        held: 0,
                        peak: 0,
                        abort_s: 0.3,
                        longest_s: 0.0,
                        submissions: 0,
                    })
                }
                Err(e) => {
                    device.destroy_device(None);
                    Err((instance, e))
                }
            }
        }
    }

    /// Whether pipeline statistics are captured.
    pub fn has_stats(&self) -> bool {
        self.exec.is_some()
    }

    /// Creates a buffer within the memory limits; returns its index.
    pub fn buffer(&mut self, bytes: u64) -> Result<usize> {
        let bytes = bytes.max(16).next_multiple_of(16);
        if bytes >= self.per_buffer || self.held + bytes > self.limit {
            return Err(Error::Range(format!(
                "f16 buffer of {bytes} bytes exceeds the limits ({} held, {} total, {} per buffer)",
                self.held, self.limit, self.per_buffer
            )));
        }
        // SAFETY: the buffer and memory belong to this device; they are
        // destroyed in `destroy` or `Drop`; the mapping stays valid until then.
        unsafe {
            let b = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(bytes)
                        .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                    None,
                )
                .map_err(vk_err("buffer"))?;
            let req = self.device.get_buffer_memory_requirements(b);
            let mem = match self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(self.mem_type),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(b, None);
                    return Err(vk_err("memory")(e));
                }
            };
            let ptr = match self.device.bind_buffer_memory(b, mem, 0).and_then(|_| {
                self.device
                    .map_memory(mem, 0, bytes, vk::MemoryMapFlags::empty())
            }) {
                Ok(p) => p.cast::<u8>(),
                Err(e) => {
                    self.device.destroy_buffer(b, None);
                    self.device.free_memory(mem, None);
                    return Err(vk_err("map")(e));
                }
            };
            self.bufs.push(Some(Buf {
                buf: b,
                mem,
                ptr,
                size: bytes,
            }));
        }
        self.held += bytes;
        self.peak = self.peak.max(self.held);
        Ok(self.bufs.len() - 1)
    }

    fn get(&self, i: usize) -> Result<&Buf> {
        self.bufs
            .get(i)
            .and_then(Option::as_ref)
            .ok_or_else(|| Error::Range(format!("f16 buffer {i} does not exist")))
    }

    /// Words of buffer `i`.
    pub fn words(&self, i: usize) -> Result<u64> {
        Ok(self.get(i)?.size / 4)
    }

    /// Writes words into buffer `i` at word `at`.
    pub fn write_u32(&mut self, i: usize, at: u64, data: &[u32]) -> Result<()> {
        let b = self.get(i)?;
        if (at + data.len() as u64) * 4 > b.size {
            return Err(Error::Range("f16 buffer write out of range".into()));
        }
        // SAFETY: the range was checked against the mapped size.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr(),
                b.ptr.cast::<u32>().add(at as usize),
                data.len(),
            );
        }
        Ok(())
    }

    /// Writes floats into buffer `i` at word `at`.
    pub fn write_f32(&mut self, i: usize, at: u64, data: &[f32]) -> Result<()> {
        let w: Vec<u32> = data.iter().map(|v| v.to_bits()).collect();
        self.write_u32(i, at, &w)
    }

    /// Reads `count` floats of buffer `i` from word `at`.
    pub fn read_f32(&self, i: usize, at: u64, count: usize) -> Result<Vec<f32>> {
        let b = self.get(i)?;
        if (at + count as u64) * 4 > b.size {
            return Err(Error::Range("f16 buffer read out of range".into()));
        }
        let mut out = vec![0f32; count];
        // SAFETY: the range was checked against the mapped size.
        unsafe {
            std::ptr::copy_nonoverlapping(
                b.ptr.cast::<f32>().add(at as usize),
                out.as_mut_ptr(),
                count,
            );
        }
        Ok(out)
    }

    /// Fills buffer `i` with a word (host write).
    pub fn fill(&mut self, i: usize, value: u32) -> Result<()> {
        let words = self.words(i)? as usize;
        self.write_u32(i, 0, &vec![value; words])
    }

    /// Releases buffer `i`.
    pub fn destroy(&mut self, i: usize) {
        if let Some(Some(b)) = self.bufs.get_mut(i).map(Option::take) {
            // SAFETY: no submission is pending (every run waits); sets that
            // name the buffer are dropped from the cache first.
            unsafe {
                let stale: Vec<[usize; F16_BINDINGS]> = self
                    .sets
                    .keys()
                    .filter(|k| k.contains(&i))
                    .copied()
                    .collect();
                for k in stale {
                    self.sets.remove(&k);
                }
                self.device.unmap_memory(b.mem);
                self.device.destroy_buffer(b.buf, None);
                self.device.free_memory(b.mem, None);
            }
            self.held = self.held.saturating_sub(b.size);
        }
    }

    /// The pipeline of kernel `id` from `spirv` (built once). With
    /// `subgroup` the pipeline runs with that subgroup size.
    pub fn pipeline(&mut self, id: &str, spirv: &[u32], subgroup: Option<u32>) -> Result<usize> {
        if let Some(p) = self.ids.get(id) {
            return Ok(*p);
        }
        let d = &self.device;
        // SAFETY: module and create-infos live during the call; the module
        // is destroyed right after the pipeline is made.
        let pipe = unsafe {
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                .map_err(vk_err("shader module"))?;
            let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(subgroup.unwrap_or(32));
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            if subgroup.is_some() && self.subgroup_control {
                stage = stage
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
                    .push_next(&mut req);
            }
            let mut flags = vk::PipelineCreateFlags::empty();
            if self.exec.is_some() {
                flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
                if self.representations {
                    flags |= vk::PipelineCreateFlags::CAPTURE_INTERNAL_REPRESENTATIONS_KHR;
                }
            }
            let ci = [vk::ComputePipelineCreateInfo::default()
                .flags(flags)
                .stage(stage)
                .layout(self.layout)];
            let r = d.create_compute_pipelines(vk::PipelineCache::null(), &ci, None);
            d.destroy_shader_module(module, None);
            r.map_err(|(_, e)| vk_err("pipeline")(e))?[0]
        };
        self.pipes.push(pipe);
        self.reports.push(None);
        let i = self.pipes.len() - 1;
        self.ids.insert(id.to_string(), i);
        Ok(i)
    }

    /// Statistics and representations of pipeline `i` (empty without the
    /// extension).
    pub fn report(&mut self, i: usize) -> Result<F16Report> {
        if let Some(Some(r)) = self.reports.get(i) {
            return Ok(r.clone());
        }
        let Some(ext) = &self.exec else {
            return Ok(F16Report::default());
        };
        let pipe = *self
            .pipes
            .get(i)
            .ok_or_else(|| Error::Range("no such pipeline".into()))?;
        let mut rep = F16Report::default();
        // SAFETY: queries on a live pipeline built with the capture flags;
        // buffers are sized from the driver's own answers.
        unsafe {
            let execs = ext
                .get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipe))
                .map_err(vk_err("executable properties"))?;
            for x in 0..execs.len() as u32 {
                let info = vk::PipelineExecutableInfoKHR::default()
                    .pipeline(pipe)
                    .executable_index(x);
                let stats = ext
                    .get_pipeline_executable_statistics(&info)
                    .map_err(vk_err("executable statistics"))?;
                for s in stats {
                    let value = match s.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => f64::from(s.value.b32),
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64 as f64,
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => s.value.u64 as f64,
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => s.value.f64,
                        _ => f64::NAN,
                    };
                    rep.stats.push((cstr(&s.name), value));
                }
                if self.representations {
                    let f = ext
                        .fp()
                        .get_pipeline_executable_internal_representations_khr;
                    let mut count = 0u32;
                    if f(
                        self.device.handle(),
                        &info,
                        &mut count,
                        std::ptr::null_mut(),
                    ) != vk::Result::SUCCESS
                    {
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
        if let Some(slot) = self.reports.get_mut(i) {
            *slot = Some(rep.clone());
        }
        Ok(rep)
    }

    fn set(&mut self, buffers: [usize; F16_BINDINGS]) -> Result<vk::DescriptorSet> {
        if let Some(s) = self.sets.get(&buffers) {
            return Ok(*s);
        }
        let handles: Vec<vk::Buffer> = buffers
            .iter()
            .map(|i| self.get(*i).map(|b| b.buf))
            .collect::<Result<_>>()?;
        let d = &self.device;
        // SAFETY: the set is allocated from this device's pool and written
        // with live buffers; it is never freed individually (pool reset at
        // drop).
        let set = unsafe {
            let dsls = [self.dsl];
            let set = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.dpool)
                        .set_layouts(&dsls),
                )
                .map_err(vk_err("descriptor set"))?[0];
            let infos: Vec<[vk::DescriptorBufferInfo; 1]> = handles
                .iter()
                .map(|b| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(*b)
                        .offset(0)
                        .range(vk::WHOLE_SIZE)]
                })
                .collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(b, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(b as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            d.update_descriptor_sets(&writes, &[]);
            set
        };
        self.sets.insert(buffers, set);
        Ok(set)
    }

    /// Runs the dispatches `repeat` times in one submission (a barrier
    /// after every dispatch) and waits; returns the seconds (host clock
    /// around submit and fence). A submission above the abort limit is a
    /// safety stop.
    pub fn run(&mut self, dispatches: &[F16Dispatch], repeat: usize) -> Result<f64> {
        let sets: Vec<vk::DescriptorSet> = dispatches
            .iter()
            .map(|d| self.set(d.buffers))
            .collect::<Result<_>>()?;
        for d in dispatches {
            if d.pipeline >= self.pipes.len() {
                return Err(Error::Range("no such pipeline".into()));
            }
        }
        let d = &self.device;
        // SAFETY: the command buffer is recorded, submitted and waited for
        // here; it and the fence are freed before returning.
        let t = unsafe {
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .command_buffer_count(1),
                )
                .map_err(vk_err("command buffer"))?[0];
            let fence = match d.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(f) => f,
                Err(e) => {
                    d.free_command_buffers(self.pool, &[cb]);
                    return Err(vk_err("fence")(e));
                }
            };
            let r = (|| -> Result<f64> {
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                    .map_err(vk_err("begin"))?;
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                for _ in 0..repeat.max(1) {
                    for (x, s) in dispatches.iter().zip(&sets) {
                        d.cmd_bind_pipeline(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            self.pipes[x.pipeline],
                        );
                        d.cmd_bind_descriptor_sets(
                            cb,
                            vk::PipelineBindPoint::COMPUTE,
                            self.layout,
                            0,
                            &[*s],
                            &[],
                        );
                        let pc: Vec<u8> = x.pc.iter().flat_map(|w| w.to_le_bytes()).collect();
                        d.cmd_push_constants(
                            cb,
                            self.layout,
                            vk::ShaderStageFlags::COMPUTE,
                            0,
                            &pc,
                        );
                        d.cmd_dispatch(cb, x.grid[0], x.grid[1], x.grid[2]);
                        d.cmd_pipeline_barrier(
                            cb,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            vk::DependencyFlags::empty(),
                            &barrier,
                            &[],
                            &[],
                        );
                    }
                }
                d.end_command_buffer(cb).map_err(vk_err("end"))?;
                let cbs = [cb];
                let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
                let t = Instant::now();
                d.queue_submit(self.queue, &si, fence)
                    .map_err(vk_err("submit"))?;
                // A fence wait of 3 s at most: far above the abort limit.
                d.wait_for_fences(&[fence], true, 3_000_000_000)
                    .map_err(vk_err("wait"))?;
                Ok(t.elapsed().as_secs_f64())
            })();
            d.destroy_fence(fence, None);
            d.free_command_buffers(self.pool, &[cb]);
            r?
        };
        self.submissions += 1;
        self.longest_s = self.longest_s.max(t);
        if t > self.abort_s {
            return Err(Error::SafetyStop {
                seconds: t,
                limit: self.abort_s,
            });
        }
        Ok(t)
    }
}

impl Drop for F16Device {
    fn drop(&mut self) {
        // SAFETY: orderly teardown of objects this value owns; the device is
        // idle after the wait.
        unsafe {
            let _ = self.device.device_wait_idle();
            for b in self.bufs.drain(..).flatten() {
                self.device.unmap_memory(b.mem);
                self.device.destroy_buffer(b.buf, None);
                self.device.free_memory(b.mem, None);
            }
            for p in self.pipes.drain(..) {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_descriptor_pool(self.dpool, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.dsl, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
