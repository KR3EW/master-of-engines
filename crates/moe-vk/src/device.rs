//! Device selection, capability check list, buffers, pipelines and the
//! execution of pre-recorded command sequences.
//!
//! Only core Vulkan 1.2 is used (SPIR-V is built for Vulkan 1.1), so the same
//! code runs on RADV, on software Vulkan (lavapipe) and on MoltenVK.

use crate::ahead::AheadReport;
use crate::audit;
use crate::counters::{Counters, PassStats};
use crate::error::{Error, Result, vk_err};
use crate::pace::Mark;
use ash::{Device, Entry, Instance, vk};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::ffi::{CStr, c_char};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::time::Instant;

/// Number of storage-buffer bindings every kernel sees (set 0, bindings 0..6).
pub const BINDINGS: usize = 6;
/// Number of 32-bit push-constant words every kernel sees.
pub const PC_WORDS: usize = 16;

/// Handle of a device buffer. Handles are never reused.
/// Words go to the device as they lie in memory.
const _: () = assert!(cfg!(target_endian = "little"));

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferId(pub u32);

/// Handle of a compute pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PipelineId(pub u32);

/// Where host-visible buffers are allocated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryPreference {
    /// [`MemoryPreference::System`] on an integrated GPU that offers it, else
    /// [`MemoryPreference::DeviceLocal`] (default).
    Auto,
    /// Host-visible memory of the device-local heap.
    DeviceLocal,
    /// Host-visible, write-combined system memory outside the device-local heap. On an
    /// integrated AMD GPU it is the same memory, but it leaves the small fixed part free, the
    /// only place for page tables ([`crate::headroom`]).
    System,
    /// Host-visible, CPU-cached memory outside the device-local heap.
    Host,
}

/// The order in which commands between two barriers are recorded, for checks.
///
/// Nothing orders these commands, so a program that is right gives the same bits either way. A
/// driver that runs one after the other (a software device) hides a missing barrier in the usual
/// order; in the other one a command that needs an earlier one of its group runs before it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Turned {
    /// As planned.
    #[default]
    Off,
    /// Every group between two barriers from its last command to its first.
    Groups,
    /// The same, with this barrier of every sequence left out (counted from zero): what a program
    /// without it could do. The numbers have to differ if it is needed.
    Without(usize),
}

/// The commands in the order of [`Turned`]. Time stamps stay where they are.
fn turn(submissions: &[Vec<Cmd>], how: Turned) -> Vec<Vec<Cmd>> {
    let mut barriers = 0;
    let mut one = |cmds: &Vec<Cmd>| {
        let (mut out, mut group) = (Vec::with_capacity(cmds.len()), Vec::new());
        for c in cmds {
            match c {
                Cmd::Barrier => {
                    barriers += 1;
                    if how == Turned::Without(barriers - 1) {
                        continue;
                    }
                }
                Cmd::ResetTimestamps { .. } | Cmd::Timestamp { .. } => {}
                _ => {
                    group.push(c.clone());
                    continue;
                }
            }
            out.extend(group.drain(..).rev());
            out.push(c.clone());
        }
        out.extend(group.drain(..).rev());
        out
    };
    submissions.iter().map(&mut one).collect()
}

/// Options for [`Gpu::new`].
#[derive(Debug, Clone)]
pub struct DeviceConfig {
    /// Index into the enumeration; `None` picks the first non-CPU device.
    pub device_index: Option<usize>,
    /// Memory type preference.
    pub memory: MemoryPreference,
    /// Prefer a queue family with compute but without graphics.
    pub dedicated_compute_queue: bool,
    /// Put small buffers the host reads and writes every pass (control,
    /// tables, results) into CPU-cached host memory where the device offers
    /// it, instead of write-combined memory of the device-local heap.
    pub io_host_cached: bool,
    /// Open the device for buffers whose memory arrives later ([`sparse`]),
    /// if it can.
    pub sparse_buffers: bool,
    /// File the Vulkan pipeline cache is loaded from and saved to.
    pub pipeline_cache_file: Option<PathBuf>,
    /// Soft limit per submission in seconds (planning target and report).
    pub budget_s: f64,
    /// Hard limit: a submission longer than this stops the run with an error.
    pub abort_s: f64,
    /// Longest wait for a submission to finish, in seconds. A device that
    /// does not finish in this time (a hang, or a reset by the driver's
    /// watchdog) is marked lost: the run ends with an error instead of
    /// waiting, and nothing is torn down on the device afterwards.
    pub fence_timeout_s: f64,
    /// Smallest size the largest buffer of the device must have (a required
    /// item of the check list). [`MIN_BUFFER_BYTES`] by default, what real
    /// models need; tests with small shapes ask for what they use
    /// ([`DeviceConfig::for_test`]).
    pub min_buffer_bytes: u64,
    /// Put a full barrier before every dispatch, whatever its stage says
    /// ([`crate::seq::Work::barrier_before`]). The bits of a correct program
    /// do not change; a difference against a run without it shows a stage
    /// that reads what an earlier one wrote without waiting for it (devices
    /// that overlap dispatches, unlike Metal under MoltenVK). Slower; for
    /// checks.
    pub all_barriers: bool,
    /// For checks: runs what no barrier orders in the reverse order. See [`Turned`].
    pub turned: Turned,
    /// Every submission ends with a guard word the host checks after the
    /// fence (see [`SUBMISSION_GUARD_ENV`]): a submission the driver reports
    /// as complete although it did not run to its end becomes an error
    /// instead of silently wrong results. On by default.
    pub submission_guard: bool,
    /// Enable `VK_KHR_cooperative_matrix` with FP16 arithmetic (Vulkan 1.3
    /// instance): needed by the prefill products of the rounding class
    /// `DeviceF16`. A device without the extension is an error, not a
    /// silent fallback. Off by default.
    pub cooperative: bool,
    /// Let kernels read 16-bit values straight from buffers (`storageBuffer16BitAccess`): needed
    /// by the attention of the image encoder. A device without it is an error. Off by default.
    pub half_buffers: bool,
    /// Enable integer dot products of packed bytes (`shaderIntegerDotProduct`): needed by the
    /// screened output head. A device without them is an error. Off by default.
    pub integer_dot: bool,
    /// Open the device for a walk that fills or checks a kernel cache
    /// ([`CacheWalk`]) instead of for computing. `None` by default, and never
    /// taken from the environment: only a tool made for the walk sets it.
    pub cache_walk: Option<WalkDevice>,
    /// Upper bound of the abort limit, in seconds ([`AbortBound`]): together
    /// with the bound of the environment ([`MAX_ABORT_ENV`]) the smaller one
    /// holds. `None` (the default): only the environment's.
    pub max_abort_s: Option<f64>,
    /// Keep the processor awake while the device computes ([`crate::stir`]). `None`: no.
    pub stir: Option<crate::stir::Stir>,
    /// Microseconds before the expected end of a repeated submission from which on the waiting
    /// thread asks instead of sleeping; 0: it sleeps until the end.
    pub final_stretch_us: u32,
}

impl Default for DeviceConfig {
    fn default() -> Self {
        DeviceConfig {
            device_index: std::env::var("MOE_VK_DEVICE")
                .ok()
                .and_then(|v| v.parse().ok()),
            memory: MemoryPreference::Auto,
            sparse_buffers: false,
            dedicated_compute_queue: false,
            io_host_cached: true,
            pipeline_cache_file: None,
            budget_s: 0.3,
            abort_s: 1.0,
            fence_timeout_s: 20.0,
            min_buffer_bytes: MIN_BUFFER_BYTES,
            all_barriers: false,
            turned: Turned::Off,
            submission_guard: std::env::var(SUBMISSION_GUARD_ENV).map_or(true, |v| v.trim() != "0"),
            cooperative: false,
            half_buffers: false,
            integer_dot: false,
            cache_walk: None,
            max_abort_s: None,
            stir: None,
            final_stretch_us: 0,
        }
    }
}

/// Environment variable that switches the submission guard off (`0`) in the
/// default configuration; device tests always use it.
pub const SUBMISSION_GUARD_ENV: &str = "MOE_VK_SUBMISSION_GUARD";

/// What became of the first submission of a run ([`Gpu::front`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Front {
    /// It was not handed over.
    Kept,
    /// It was, and nobody knows how much of it ran.
    Unsure,
    /// It is complete, whatever came after it.
    Done,
}

/// Memory types by use, as indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MemoryTypes {
    main: u32,
    fallback: Option<u32>,
    io: Option<u32>,
    /// `main` is system memory beside a device-local heap of the same memory.
    system: bool,
}

/// Picks the memory types; `None` without a host-visible one.
fn choose_types(
    mem: &vk::PhysicalDeviceMemoryProperties,
    want: MemoryPreference,
    integrated: bool,
) -> Option<MemoryTypes> {
    use vk::MemoryPropertyFlags as F;
    let types = &mem.memory_types[..mem.memory_type_count as usize];
    let heap_size = |t: &vk::MemoryType| mem.memory_heaps[t.heap_index as usize].size;
    // Types with AMD's uncached flags bypass the GPU caches and are never
    // chosen; of several equal types the first wins.
    let usable = |t: &vk::MemoryType| {
        let f = t.property_flags;
        // Coherent: host writes and reads need no explicit flush.
        f.contains(F::HOST_VISIBLE | F::HOST_COHERENT)
            && !f.intersects(F::DEVICE_UNCACHED_AMD | F::DEVICE_COHERENT_AMD)
    };
    let find = |wanted: &dyn Fn(F) -> bool| {
        types
            .iter()
            .enumerate()
            .filter(|(_, t)| usable(t) && wanted(t.property_flags))
            .max_by_key(|(i, t)| (heap_size(t), std::cmp::Reverse(*i)))
            .map(|(i, _)| i as u32)
    };
    let cached = |f: F| f.contains(F::HOST_CACHED);
    let local = |f: F| f.contains(F::DEVICE_LOCAL);
    if want == MemoryPreference::System || want == MemoryPreference::Auto && integrated {
        // Without a device-local heap beside it there is nothing to keep free.
        let beside = types.iter().any(|t| local(t.property_flags));
        if let Some(main) = find(&|f| !local(f) && !cached(f)).filter(|_| beside) {
            return Some(MemoryTypes {
                main,
                // Never back into the fixed part.
                fallback: None,
                io: find(&|f| !local(f) && cached(f)),
                system: true,
            });
        }
    }
    let want_local = want != MemoryPreference::Host;
    let pick = |local_first: bool| {
        types
            .iter()
            .enumerate()
            .filter(|(_, t)| usable(t))
            .max_by_key(|(i, t)| {
                let f = t.property_flags;
                (
                    local(f) == local_first,
                    cached(f),
                    heap_size(t),
                    std::cmp::Reverse(*i),
                )
            })
            .map(|(i, _)| i as u32)
    };
    let main = pick(want_local)?;
    Some(MemoryTypes {
        main,
        fallback: pick(!want_local).filter(|f| *f != main),
        io: find(&cached),
        system: false,
    })
}

/// Smallest size of the largest buffer a device must offer by default:
/// enough for the arena chunks and work buffers of real models.
pub const MIN_BUFFER_BYTES: u64 = 256 << 20;

/// Environment variable that raises the abort limit per submission of the
/// device tests, in seconds (for a software device in CI, where one
/// submission takes far longer than on a GPU). Only
/// [`DeviceConfig::for_test`] reads it; the engine and its tools never do.
pub const TEST_ABORT_ENV: &str = "MOE_VK_TEST_ABORT_S";

/// Environment variable with an upper bound, in seconds, of the abort limit
/// per submission: for a shared device whose owner allows only short
/// submissions. Every [`Gpu::new`] reads it ([`AbortBound`]). A value that is
/// not a positive number of seconds is an error, not "no bound".
pub const MAX_ABORT_ENV: &str = "MOE_VK_MAX_ABORT_S";

/// An upper bound of the abort limit per submission of a device.
///
/// The bound only ever tightens: an abort limit above it is lowered to it,
/// one below it stays as it is, and nothing raises a limit. It holds for the
/// limit a device is opened with and for every later change
/// ([`Gpu::set_limits`]), also for a caller that allows more for a while (a
/// tool that gives the first use of the kernels a limit of its own): under a
/// bound such a submission ends with a safety stop when it takes longer. The
/// soft budget, the planning target, is not changed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AbortBound(Option<f64>);

impl AbortBound {
    /// No bound.
    pub const NONE: AbortBound = AbortBound(None);

    /// The bound of a value of [`MAX_ABORT_ENV`] (`None`: the variable is not
    /// set, or empty).
    pub fn parse(value: Option<&str>) -> Result<AbortBound> {
        let Some(text) = value.map(str::trim).filter(|v| !v.is_empty()) else {
            return Ok(AbortBound::NONE);
        };
        match text.parse::<f64>() {
            Ok(s) if s.is_finite() && s > 0.0 => Ok(AbortBound(Some(s))),
            _ => Err(Error::Plan(format!(
                "{MAX_ABORT_ENV}={text:?} is not a positive number of seconds; the bound of the abort limit must be clear"
            ))),
        }
    }

    /// The bound of the environment.
    pub fn from_env() -> Result<AbortBound> {
        match std::env::var(MAX_ABORT_ENV) {
            Ok(v) => Self::parse(Some(&v)),
            Err(std::env::VarError::NotPresent) => Ok(AbortBound::NONE),
            Err(e) => Err(Error::Plan(format!("{MAX_ABORT_ENV}: {e}"))),
        }
    }

    /// This bound and `seconds` (if any and a positive number): the smaller.
    pub fn and(self, seconds: Option<f64>) -> AbortBound {
        match (self.0, seconds.filter(|s| s.is_finite() && *s > 0.0)) {
            (Some(a), Some(b)) => AbortBound(Some(a.min(b))),
            (a, b) => AbortBound(a.or(b)),
        }
    }

    /// The bound in seconds, if there is one.
    pub fn seconds(self) -> Option<f64> {
        self.0
    }

    /// `abort_s` under the bound: never above it, never raised.
    pub fn apply(self, abort_s: f64) -> f64 {
        match self.0 {
            Some(bound) if abort_s.is_nan() || abort_s > bound => bound,
            _ => abort_s,
        }
    }
}

impl DeviceConfig {
    /// The configuration of a device test: the default, with
    /// `min_buffer_bytes` as the test needs it and, if [`TEST_ABORT_ENV`]
    /// holds a number of seconds above the default abort limit, that limit
    /// (the fence timeout grows along, so that a slow submission is reported
    /// as slow, not as a lost device). The soft budget is not changed.
    pub fn for_test(min_buffer_bytes: u64) -> DeviceConfig {
        let mut cfg = DeviceConfig {
            min_buffer_bytes,
            submission_guard: true,
            ..DeviceConfig::default()
        };
        let raised = std::env::var(TEST_ABORT_ENV)
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|s| s.is_finite() && *s > cfg.abort_s);
        if let Some(abort_s) = raised {
            cfg.abort_s = abort_s;
            cfg.fence_timeout_s = cfg.fence_timeout_s.max(2.0 * abort_s);
        }
        cfg
    }
}

/// One memory type as the device reports it.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryTypeInfo {
    /// Index of the type.
    pub index: u32,
    /// Heap it allocates from.
    pub heap: u32,
    /// Size of that heap in bytes.
    pub heap_bytes: u64,
    /// Property flags, formatted.
    pub flags: String,
    /// Mappable by the host and coherent (no explicit flush needed).
    pub host_visible: bool,
    /// On the device-local heap.
    pub device_local: bool,
    /// CPU-cached mapping.
    pub host_cached: bool,
}

/// What the device can do, as far as the engine cares.
#[derive(Debug, Clone, PartialEq)]
pub struct Capabilities {
    /// Device name as reported by the driver.
    pub device_name: String,
    /// PCI vendor id.
    pub vendor_id: u32,
    /// PCI device id.
    pub device_id: u32,
    /// Device type, formatted.
    pub device_type: String,
    /// Vulkan version of the device (major, minor, patch).
    pub api_version: (u32, u32, u32),
    /// Raw driver version.
    pub driver_version: u32,
    /// Driver name (for example `radv`).
    pub driver_name: String,
    /// Driver info string (for example the Mesa version).
    pub driver_info: String,
    /// Build of the driver ([`crate::drivers::Driver::build`]).
    pub driver_build: String,
    /// `maxStorageBufferRange`.
    pub max_storage_buffer_range: u64,
    /// `maxMemoryAllocationSize`.
    pub max_memory_allocation_size: u64,
    /// `maxPushConstantsSize`.
    pub max_push_constants_size: u32,
    /// `maxComputeWorkGroupCount`.
    pub max_work_group_count: [u32; 3],
    /// `maxComputeWorkGroupSize`.
    pub max_work_group_size: [u32; 3],
    /// `maxComputeWorkGroupInvocations`.
    pub max_work_group_invocations: u32,
    /// `maxComputeSharedMemorySize`.
    pub max_shared_memory_size: u32,
    /// Subgroup (wave) size.
    pub subgroup_size: u32,
    /// Subgroup operation classes compute kernels may use
    /// ([`crate::requires::ops`]; `0` where the stage is not compute).
    pub subgroup_ops: u32,
    /// `storageBuffer8BitAccess`.
    pub storage_buffer_8bit: bool,
    /// `storageBuffer16BitAccess`.
    pub storage_buffer_16bit: bool,
    /// `shaderInt8`.
    pub shader_int8: bool,
    /// `shaderInt16`.
    pub shader_int16: bool,
    /// `shaderFloat16`.
    pub shader_float16: bool,
    /// `shaderInt64`.
    pub shader_int64: bool,
    /// `VK_KHR_cooperative_matrix` present.
    pub cooperative_matrix: bool,
    /// The device can keep subnormal FP16 numbers (`shaderDenormPreserveFloat16`).
    pub keeps_small_f16: bool,
    /// `VK_KHR_shader_bfloat16` present.
    pub shader_bfloat16: bool,
    /// Memory types.
    pub memory_types: Vec<MemoryTypeInfo>,
    /// Has a queue family with compute.
    pub compute_queue: bool,
}

/// One line of the capability check list.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckItem {
    /// Short name of the requirement.
    pub name: &'static str,
    /// `true`: the engine cannot run without it; `false`: wanted for speed.
    pub required: bool,
    /// Whether the device satisfies it.
    pub ok: bool,
    /// What was found, and what is missing if not ok.
    pub detail: String,
}

/// One memory heap the device's buffers are allocated from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeapState {
    /// Index of the heap.
    pub heap: u32,
    /// Size the driver reports.
    pub size: u64,
    /// Whether the heap is device-local.
    pub device_local: bool,
    /// What this process may still allocate, if the driver reports it
    /// (`VK_EXT_memory_budget`; includes what this process already holds).
    pub budget: Option<u64>,
    /// What this process uses, if the driver reports it.
    pub usage: Option<u64>,
}

/// Largest buffer the engine ever creates (decision: below 4 GiB per buffer).
pub const BUFFER_LIMIT: u64 = (1 << 32) - (1 << 16);

impl Capabilities {
    /// What compute kernels may rely on ([`crate::requires`]).
    pub fn limits(&self) -> crate::requires::Limits {
        crate::requires::Limits {
            subgroup_size: self.subgroup_size,
            subgroup_ops: self.subgroup_ops,
            shared_bytes: self.max_shared_memory_size,
        }
    }

    /// Largest buffer usable on this device, capped at [`BUFFER_LIMIT`].
    pub fn max_buffer_bytes(&self) -> u64 {
        self.max_storage_buffer_range
            .min(self.max_memory_allocation_size)
            .min(BUFFER_LIMIT)
            & !0xFFFF
    }

    /// The check list: what the engine needs, what it found, what is missing
    /// (with the default [`MIN_BUFFER_BYTES`]).
    pub fn checklist(&self) -> Vec<CheckItem> {
        self.checklist_for(MIN_BUFFER_BYTES)
    }

    /// The check list for a device whose largest buffer must hold at least
    /// `min_buffer_bytes` ([`DeviceConfig::min_buffer_bytes`]).
    pub fn checklist_for(&self, min_buffer_bytes: u64) -> Vec<CheckItem> {
        let (maj, min, _) = self.api_version;
        let flag = |name: &'static str, required: bool, ok: bool, what: &str| CheckItem {
            name,
            required,
            ok,
            detail: if ok {
                format!("{what}: yes")
            } else {
                format!("{what}: missing")
            },
        };
        let host_visible = self.memory_types.iter().any(|t| t.host_visible);
        let host_local = self
            .memory_types
            .iter()
            .any(|t| t.host_visible && t.device_local);
        vec![
            CheckItem {
                name: "vulkan-1.2",
                required: true,
                ok: (maj, min) >= (1, 2),
                detail: format!("device reports Vulkan {maj}.{min}, need 1.2 or newer"),
            },
            flag(
                "compute-queue",
                true,
                self.compute_queue,
                "queue family with compute",
            ),
            flag(
                "host-visible-memory",
                true,
                host_visible,
                "mappable memory type",
            ),
            flag(
                "host-visible-device-local-memory",
                false,
                host_local,
                "mappable memory on the device-local heap",
            ),
            CheckItem {
                name: if min_buffer_bytes == MIN_BUFFER_BYTES {
                    "buffer-256-mib"
                } else {
                    "buffer-minimum"
                },
                required: true,
                ok: self.max_buffer_bytes() >= min_buffer_bytes,
                detail: format!(
                    "largest buffer {} bytes (storage range {}, allocation {}), need {} MiB",
                    self.max_buffer_bytes(),
                    self.max_storage_buffer_range,
                    self.max_memory_allocation_size,
                    min_buffer_bytes >> 20
                ),
            },
            CheckItem {
                name: "buffer-near-4-gib",
                required: false,
                ok: self.max_buffer_bytes() >= 3 << 30,
                detail: format!(
                    "largest buffer {} bytes; smaller buffers mean more arena chunks",
                    self.max_buffer_bytes()
                ),
            },
            CheckItem {
                name: "push-constants-64",
                required: true,
                ok: self.max_push_constants_size >= (PC_WORDS * 4) as u32,
                detail: format!("maxPushConstantsSize {}", self.max_push_constants_size),
            },
            CheckItem {
                name: "work-group-128",
                required: true,
                ok: self.max_work_group_size[0] >= 128 && self.max_work_group_invocations >= 128,
                detail: format!(
                    "maxComputeWorkGroupSize.x {}, invocations {}",
                    self.max_work_group_size[0], self.max_work_group_invocations
                ),
            },
            CheckItem {
                name: "shared-memory-16k",
                required: true,
                ok: self.max_shared_memory_size >= 16384,
                detail: format!("maxComputeSharedMemorySize {}", self.max_shared_memory_size),
            },
            CheckItem {
                name: "subgroup-size",
                required: false,
                ok: self.subgroup_size >= 32,
                detail: format!(
                    "subgroup size {} (kernels are planned for 32 or 64)",
                    self.subgroup_size
                ),
            },
            flag(
                "storage-8bit",
                false,
                self.storage_buffer_8bit,
                "storageBuffer8BitAccess",
            ),
            flag(
                "storage-16bit",
                false,
                self.storage_buffer_16bit,
                "storageBuffer16BitAccess",
            ),
            flag("shader-int8", false, self.shader_int8, "shaderInt8"),
            flag("shader-int16", false, self.shader_int16, "shaderInt16"),
            flag(
                "shader-float16",
                false,
                self.shader_float16,
                "shaderFloat16",
            ),
            flag(
                "cooperative-matrix",
                false,
                self.cooperative_matrix,
                "VK_KHR_cooperative_matrix (prefill kernels)",
            ),
            flag(
                "shader-bfloat16",
                false,
                self.shader_bfloat16,
                "VK_KHR_shader_bfloat16 (not needed: BF16 is widened in the kernel)",
            ),
        ]
    }

    /// Names and details of the required items the device lacks (with the
    /// default [`MIN_BUFFER_BYTES`]).
    pub fn missing_required(&self) -> Vec<String> {
        self.missing_required_for(MIN_BUFFER_BYTES)
    }

    /// Like [`Capabilities::missing_required`], for a minimum size of the
    /// largest buffer of `min_buffer_bytes`.
    pub fn missing_required_for(&self, min_buffer_bytes: u64) -> Vec<String> {
        self.checklist_for(min_buffer_bytes)
            .into_iter()
            .filter(|c| c.required && !c.ok)
            .map(|c| format!("{}: {}", c.name, c.detail))
            .collect()
    }

    /// The driver. In a walk for another device ([`WalkDevice::Named`]) its name and version are
    /// those of that device, the build is that of the driver in use.
    pub fn driver(&self) -> crate::drivers::Driver {
        crate::drivers::Driver {
            name: self.driver_name.clone(),
            info: self.driver_info.clone(),
            build: self.driver_build.clone(),
        }
    }

    /// Key for stored tuning results: device, driver and driver version.
    pub fn tuning_key(&self) -> String {
        format!(
            "{:04x}:{:04x}|{}|{}|{}|{}",
            self.vendor_id,
            self.device_id,
            self.device_name,
            self.driver_name,
            self.driver_info,
            self.driver_version
        )
    }

    /// The capabilities as JSON (no host names, paths or addresses).
    pub fn to_json(&self) -> Value {
        json!({
            "device_name": self.device_name,
            "vendor_id": format!("0x{:04x}", self.vendor_id),
            "device_id": format!("0x{:04x}", self.device_id),
            "device_type": self.device_type,
            "api_version": format!("{}.{}.{}", self.api_version.0, self.api_version.1, self.api_version.2),
            "driver_version_raw": self.driver_version,
            "driver_name": self.driver_name,
            "driver_info": self.driver_info,
            "max_storage_buffer_range": self.max_storage_buffer_range,
            "max_memory_allocation_size": self.max_memory_allocation_size,
            "max_buffer_bytes_used": self.max_buffer_bytes(),
            "max_work_group_count": self.max_work_group_count,
            "max_work_group_size": self.max_work_group_size,
            "max_shared_memory_size": self.max_shared_memory_size,
            "subgroup_size": self.subgroup_size,
            "subgroup_ops": self.subgroup_ops,
            "storage_buffer_8bit": self.storage_buffer_8bit,
            "storage_buffer_16bit": self.storage_buffer_16bit,
            "shader_int8": self.shader_int8,
            "shader_int16": self.shader_int16,
            "shader_float16": self.shader_float16,
            "shader_int64": self.shader_int64,
            "cooperative_matrix": self.cooperative_matrix,
            "keeps_small_f16": self.keeps_small_f16,
            "shader_bfloat16": self.shader_bfloat16,
            "memory_types": self.memory_types.iter().map(|t| json!({
                "index": t.index, "heap": t.heap, "heap_bytes": t.heap_bytes, "flags": t.flags,
            })).collect::<Vec<_>>(),
            "checklist": self.checklist().iter().map(|c| json!({
                "name": c.name, "required": c.required, "ok": c.ok, "detail": c.detail,
            })).collect::<Vec<_>>(),
        })
    }
}

/// Whether subgroups of `lanes` lanes are among the sizes `lo..=hi` a device offers.
pub(crate) fn offers_lanes((lo, hi): (u32, u32), lanes: u32) -> Result<()> {
    if (lo..=hi).contains(&lanes) {
        return Ok(());
    }
    Err(Error::Missing(format!(
        "these matrix kernels need subgroups of {lanes} lanes; the device offers {lo} to {hi}"
    )))
}

fn keeps_small(keeps: bool) -> Result<()> {
    if keeps {
        return Ok(());
    }
    Err(Error::Missing(
        "`expert_lean` needs a driver that keeps subnormal FP16 numbers (shaderDenormPreserveFloat16)"
            .into(),
    ))
}

/// What kernels that load halves from a buffer one by one need.
fn halves(enabled: bool, keeps: bool) -> Result<()> {
    if enabled && keeps {
        return Ok(());
    }
    Err(Error::Missing(
        "`half_gdp`, `half_streams` and `half_experts` need 16-bit values in buffers and a driver that keeps subnormal FP16 numbers (storageBuffer16BitAccess, shaderDenormPreserveFloat16)"
            .into(),
    ))
}

#[test]
fn stored_halves_need_both_features() {
    assert!(halves(true, true).is_ok());
    for (enabled, keeps) in [(false, true), (true, false)] {
        assert!(
            halves(enabled, keeps)
                .unwrap_err()
                .to_string()
                .contains("`half_gdp`")
        );
    }
}

#[test]
fn lean_products_need_small_numbers() {
    assert!(keeps_small(true).is_ok());
    let e = keeps_small(false).unwrap_err().to_string();
    assert!(
        e.contains("`expert_lean`") && e.contains("subnormal"),
        "{e}"
    );
}

#[test]
fn matrix_kernels_need_their_number_of_lanes() {
    for range in [(32, 64), (8, 32), (32, 32)] {
        assert!(offers_lanes(range, 32).is_ok());
    }
    // llvmpipe, and a device of 64 lanes only.
    for range in [(8, 8), (64, 64)] {
        let e = offers_lanes(range, 32).unwrap_err().to_string();
        assert!(e.contains("subgroups of 32 lanes"), "{e}");
    }
}

/// Whether compute pipelines may require a subgroup size, and the range.
fn size_control_support(
    instance: &Instance,
    pd: vk::PhysicalDevice,
    exts: &[vk::ExtensionProperties],
) -> Option<(u32, u32)> {
    if !exts
        .iter()
        .any(|e| cstr(&e.extension_name) == "VK_EXT_subgroup_size_control")
    {
        return None;
    }
    let mut feat = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    // SAFETY: read-only queries; the chained structures live until the calls
    // return and are only read afterwards.
    unsafe {
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut feat);
        instance.get_physical_device_features2(pd, &mut f2);
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        instance.get_physical_device_properties2(pd, &mut p2);
    }
    (feat.subgroup_size_control == vk::TRUE
        && props
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE))
    .then_some((props.min_subgroup_size, props.max_subgroup_size))
}

fn cstr(raw: &[c_char]) -> String {
    // SAFETY: Vulkan guarantees these fixed-size name arrays are NUL-terminated.
    unsafe { CStr::from_ptr(raw.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub(crate) fn load_entry() -> Result<Entry> {
    if let Some(entry) = crate::null_driver::entry() {
        return Ok(entry);
    }
    // SAFETY: loading the system Vulkan loader; its initialisers are trusted.
    unsafe {
        if let Ok(path) = std::env::var("MOE_VULKAN_LIB") {
            return Entry::load_from(path).map_err(|e| Error::Loader(e.to_string()));
        }
        let first = Entry::load();
        if let Ok(e) = first {
            return Ok(e);
        }
        // Package managers on macOS install the loader outside the default search path.
        for path in [
            "/opt/homebrew/lib/libvulkan.dylib",
            "/usr/local/lib/libvulkan.dylib",
        ] {
            if std::path::Path::new(path).exists()
                && let Ok(e) = Entry::load_from(path)
            {
                return Ok(e);
            }
        }
        first.map_err(|e| Error::Loader(e.to_string()))
    }
}

fn make_instance(entry: &Entry) -> Result<Instance> {
    make_instance_api(entry, false)
}

/// The instance; with `vk13` for Vulkan 1.3 (SPIR-V 1.6 of the cooperative
/// matrix kernels).
fn make_instance_api(entry: &Entry, vk13: bool) -> Result<Instance> {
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
        .application_name(c"moe-vk")
        .api_version(vk::make_api_version(0, 1, if vk13 { 3 } else { 2 }, 0));
    let ci = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .flags(flags);
    match crate::validation::create_instance(entry, ci, &names)? {
        Ok(instance) => Ok(instance),
        // A loader without any driver behind it: there is no device here, which callers
        // treat differently from a device that fails.
        Err(vk::Result::ERROR_INCOMPATIBLE_DRIVER) => Err(Error::NoDevice(
            "the Vulkan loader found no driver (create instance: ERROR_INCOMPATIBLE_DRIVER)"
                .to_owned(),
        )),
        Err(e) => Err(vk_err("create instance")(e)),
    }
}

/// Whose kernels a walk over a kernel cache compiles ([`CacheWalk`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalkDevice {
    /// The device the walk runs on: its cache is filled or checked without
    /// running anything.
    This,
    /// Another device by its name in [`WALK_DEVICES`]: the device reports
    /// that identity, so that every choice made from it (the kernel tuning,
    /// the prefill profiles and tiles) is the one that device makes.
    Named(String),
}

impl WalkDevice {
    /// From a name: `this`, or a name of [`WALK_DEVICES`].
    pub fn from_name(name: &str) -> Result<WalkDevice> {
        let name = name.trim();
        if name == "this" {
            return Ok(WalkDevice::This);
        }
        if WALK_DEVICES.iter().any(|d| d.name == name) {
            return Ok(WalkDevice::Named(name.to_string()));
        }
        let known: Vec<&str> = WALK_DEVICES.iter().map(|d| d.name).collect();
        Err(Error::Plan(format!(
            "kernel cache walk: unknown device `{name}` (known: this, {})",
            known.join(", ")
        )))
    }

    /// The name [`WalkDevice::from_name`] reads.
    pub fn name(&self) -> &str {
        match self {
            WalkDevice::This => "this",
            WalkDevice::Named(n) => n,
        }
    }
}

/// What a walk reports of another device: everything a kernel or a plan is
/// chosen from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WalkIdentity {
    /// Name for [`WalkDevice::Named`].
    pub name: &'static str,
    /// Device name as its driver reports it.
    pub device_name: &'static str,
    /// Driver name.
    pub driver_name: &'static str,
    /// Driver information.
    pub driver_info: &'static str,
    /// Subgroup size.
    pub subgroup_size: u32,
    /// Subgroup operation classes of compute kernels ([`crate::requires::ops`]).
    pub subgroup_ops: u32,
    /// Workgroup memory in bytes.
    pub shared_bytes: u32,
}

/// The devices a kernel cache can be walked for on another machine.
pub const WALK_DEVICES: &[WalkIdentity] = &[WalkIdentity {
    name: "radeon-8060s-radv",
    device_name: "AMD Radeon 8060S Graphics (RADV STRIX_HALO)",
    driver_name: "radv",
    driver_info: "Mesa 26.3.2",
    subgroup_size: 64,
    // RADV offers every subgroup operation class to compute kernels.
    subgroup_ops: 0xff,
    shared_bytes: 65536,
}];

/// State of a device opened for a walk over a kernel cache
/// ([`DeviceConfig::cache_walk`]).
///
/// A walk goes through the programs of a configuration the way a run does,
/// so that every kernel the configuration needs is looked up in the kernel
/// cache (and compiled into it where a compiler is there), but **no kernel
/// ever runs**: such a device may report the identity of another device, and
/// a kernel built for that device computes nothing meaningful on this one.
///
/// - Every attempt to run a recorded sequence is refused with
///   [`Error::CacheWalk`].
/// - Only after [`Gpu::begin_cache_walk`] a run is skipped instead: it
///   returns at once, nothing is submitted, the buffers keep what the host
///   wrote. Whoever begins a walk knows that everything read back from the
///   device from then on is void; the tools that offer a walk write no
///   results.
/// - A kernel this device cannot create (for example one that takes more
///   workgroup memory than it has) or that is missing in the cache while no
///   compiler is there is replaced by a kernel that does nothing, and listed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheWalk {
    /// Whose kernels are compiled.
    pub device: WalkDevice,
    /// [`Gpu::begin_cache_walk`] was called: runs are skipped, not refused.
    pub begun: bool,
    /// Submissions skipped so far.
    pub skipped_submissions: u64,
    /// Keys of the kernels this device could not create.
    pub not_created: Vec<String>,
    /// Number (word 2 of the SPIR-V) and key of every pipeline, in the order they were made (the
    /// number of a pipeline is its place): connects the
    /// keys to the sources of [`crate::compile::Compiler::record_sources`].
    pub(crate) pipelines: Vec<(u32, String)>,
    /// Round of the warm-up, and the rounds each pipeline was used in, as bits.
    pub(crate) round: u8,
    pub(crate) rounds: HashMap<u32, u8>,
    /// The commands of every chunk of a prompt as text, if asked for
    /// ([`Gpu::note_chunk_commands`]).
    pub(crate) commands: Option<Vec<String>>,
    /// Push constants of each pipeline that were no multiple of four in some dispatch, as bits
    /// ([`crate::matrix_rows`]).
    pub(crate) uneven: HashMap<u32, u16>,
}

/// An empty compute kernel (`void main() {}`, 64 lanes): stands in, during a
/// walk over a kernel cache, for a kernel this device cannot create or that
/// the cache lacks.
pub(crate) const EMPTY_KERNEL: [u32; 92] = [
    0x07230203, 0x00010500, 0x000d000b, 0x0000000b, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0005000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060010, 0x00000004, 0x00000011,
    0x00000040, 0x00000001, 0x00000001, 0x00030003, 0x00000002, 0x000001c2, 0x000a0004, 0x475f4c47,
    0x4c474f4f, 0x70635f45, 0x74735f70, 0x5f656c79, 0x656e696c, 0x7269645f, 0x69746365, 0x00006576,
    0x00080004, 0x475f4c47, 0x4c474f4f, 0x6e695f45, 0x64756c63, 0x69645f65, 0x74636572, 0x00657669,
    0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00040047, 0x0000000a, 0x0000000b, 0x00000019,
    0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00040015, 0x00000006, 0x00000020,
    0x00000000, 0x00040017, 0x00000007, 0x00000006, 0x00000003, 0x0004002b, 0x00000006, 0x00000008,
    0x00000040, 0x0004002b, 0x00000006, 0x00000009, 0x00000001, 0x0006002c, 0x00000007, 0x0000000a,
    0x00000008, 0x00000009, 0x00000009, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x000100fd, 0x00010038,
];

/// [`EMPTY_KERNEL`] with a number of its own that asks for `caps` and has memory model `model`.
pub(crate) fn empty_kernel(number: u32, caps: &[u32], model: u32) -> Vec<u32> {
    // Behind the header: one capability, the import of the instructions of GLSL, the model.
    let mut w = EMPTY_KERNEL[..5].to_vec();
    w[2] = number;
    w.extend(caps.iter().flat_map(|c| [2 << 16 | 17, *c]));
    w.extend(&EMPTY_KERNEL[7..15]);
    w.push(model);
    w.extend(&EMPTY_KERNEL[16..]);
    w
}

/// The capabilities a walk plans with: those of the device itself, or with
/// the identity of the named device.
fn walk_caps(mut caps: Capabilities, walk: Option<&WalkDevice>) -> Result<Capabilities> {
    let Some(WalkDevice::Named(name)) = walk else {
        return Ok(caps);
    };
    let id = WALK_DEVICES
        .iter()
        .find(|d| d.name == name)
        .ok_or_else(|| Error::Plan(format!("kernel cache walk: unknown device `{name}`")))?;
    caps.device_name = id.device_name.to_string();
    caps.driver_name = id.driver_name.to_string();
    caps.driver_info = id.driver_info.to_string();
    caps.subgroup_size = id.subgroup_size;
    caps.subgroup_ops = id.subgroup_ops;
    caps.max_shared_memory_size = id.shared_bytes;
    caps.keeps_small_f16 = true;
    Ok(caps)
}

fn query_caps(instance: &Instance, pd: vk::PhysicalDevice) -> Result<Capabilities> {
    // SAFETY: `pd` belongs to `instance`; all queries are read-only.
    let (props, qf, mem, exts) = unsafe {
        (
            instance.get_physical_device_properties(pd),
            instance.get_physical_device_queue_family_properties(pd),
            instance.get_physical_device_memory_properties(pd),
            instance
                .enumerate_device_extension_properties(pd)
                .map_err(vk_err("device extensions"))?,
        )
    };
    let api = (
        vk::api_version_major(props.api_version),
        vk::api_version_minor(props.api_version),
        vk::api_version_patch(props.api_version),
    );
    let has_ext = |name: &str| exts.iter().any(|e| cstr(&e.extension_name) == name);
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut maint3 = vk::PhysicalDeviceMaintenance3Properties::default();
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut float = vk::PhysicalDeviceFloatControlsProperties::default();
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut base = vk::PhysicalDeviceFeatures::default();
    if (api.0, api.1) >= (1, 2) {
        let mut p2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut subgroup)
            .push_next(&mut maint3)
            .push_next(&mut driver)
            .push_next(&mut float);
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12);
        // SAFETY: the chained structures are core in Vulkan 1.2, which the
        // device reports; they live until the calls return.
        unsafe {
            instance.get_physical_device_properties2(pd, &mut p2);
            instance.get_physical_device_features2(pd, &mut f2);
        }
        base = f2.features;
    }
    let types = &mem.memory_types[..mem.memory_type_count as usize];
    let memory_types = types
        .iter()
        .enumerate()
        .map(|(i, t)| MemoryTypeInfo {
            index: i as u32,
            heap: t.heap_index,
            heap_bytes: mem.memory_heaps[t.heap_index as usize].size,
            flags: format!("{:?}", t.property_flags),
            host_visible: t.property_flags.contains(
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            ),
            device_local: t
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL),
            host_cached: t
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_CACHED),
        })
        .collect();
    let l = &props.limits;
    Ok(Capabilities {
        device_name: cstr(&props.device_name),
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        device_type: format!("{:?}", props.device_type),
        api_version: api,
        driver_version: props.driver_version,
        driver_name: cstr(&driver.driver_name),
        driver_info: cstr(&driver.driver_info),
        driver_build: props
            .pipeline_cache_uuid
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
        max_storage_buffer_range: u64::from(l.max_storage_buffer_range),
        max_memory_allocation_size: if maint3.max_memory_allocation_size == 0 {
            1 << 30
        } else {
            maint3.max_memory_allocation_size
        },
        max_push_constants_size: l.max_push_constants_size,
        max_work_group_count: l.max_compute_work_group_count,
        max_work_group_size: l.max_compute_work_group_size,
        max_work_group_invocations: l.max_compute_work_group_invocations,
        max_shared_memory_size: l.max_compute_shared_memory_size,
        subgroup_size: subgroup.subgroup_size,
        subgroup_ops: if subgroup
            .supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        {
            subgroup.supported_operations.as_raw()
        } else {
            0
        },
        storage_buffer_8bit: f12.storage_buffer8_bit_access == vk::TRUE,
        storage_buffer_16bit: f11.storage_buffer16_bit_access == vk::TRUE,
        shader_int8: f12.shader_int8 == vk::TRUE,
        shader_int16: base.shader_int16 == vk::TRUE,
        shader_float16: f12.shader_float16 == vk::TRUE,
        shader_int64: base.shader_int64 == vk::TRUE,
        cooperative_matrix: has_ext("VK_KHR_cooperative_matrix"),
        keeps_small_f16: float.shader_denorm_preserve_float16 == vk::TRUE,
        shader_bfloat16: has_ext("VK_KHR_shader_bfloat16"),
        memory_types,
        compute_queue: qf
            .iter()
            .any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)),
    })
}

/// State of the host memory that matters for bandwidth-bound kernels:
/// fragmented memory makes them slower. Linux only; `None` elsewhere.
///
/// Reports available memory, transparent huge page setting and the number of
/// free blocks of at least 2 MiB (buddy order 9 and above).
pub fn host_memory_state() -> Option<Value> {
    if crate::null_driver::enabled() {
        return None;
    }
    let meminfo = crate::headroom::meminfo()?;
    let kib = |name: &str| {
        meminfo
            .lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
    };
    let free_2mib_blocks = std::fs::read_to_string("/proc/buddyinfo").ok().map(|b| {
        b.lines()
            .map(|l| {
                // "Node 0, zone Normal  c0 c1 ... c10": counts per order.
                l.split_whitespace()
                    .skip(4)
                    .enumerate()
                    .filter(|(order, _)| *order >= 9)
                    .filter_map(|(order, c)| Some(c.parse::<u64>().ok()? << (order - 9)))
                    .sum::<u64>()
            })
            .sum::<u64>()
    });
    let thp = std::fs::read_to_string("/sys/kernel/mm/transparent_hugepage/enabled")
        .ok()
        .map(|s| s.trim().to_string());
    let available = kib("MemAvailable:");
    let warning = match (free_2mib_blocks, available) {
        (Some(blocks), Some(avail)) if blocks * 2048 < avail / 4 => Some(
            "less than a quarter of the available memory is free in blocks of 2 MiB: memory is fragmented, bandwidth-bound kernels may run 20 to 50 % slower",
        ),
        _ => None,
    };
    Some(json!({
        "mem_total_kib": kib("MemTotal:"),
        "mem_available_kib": available,
        "free_2mib_blocks": free_2mib_blocks,
        "transparent_hugepage": thp,
        "warning": warning,
    }))
}

/// Lists the capabilities of every Vulkan device without creating a logical device.
pub fn probe() -> Result<Vec<Capabilities>> {
    let entry = load_entry()?;
    let instance = make_instance(&entry)?;
    // SAFETY: instance is valid; destroyed below on every path.
    let pds = unsafe { instance.enumerate_physical_devices() };
    let out = pds
        .map_err(vk_err("enumerate devices"))
        .and_then(|pds| pds.iter().map(|pd| query_caps(&instance, *pd)).collect());
    // SAFETY: nothing created from the instance is alive.
    unsafe { crate::validation::destroy_instance(&instance) };
    out
}

/// What the device a backend would open reports, without opening it.
pub fn in_use() -> Result<Capabilities> {
    let index = DeviceConfig::default().device_index;
    let entry = load_entry()?;
    let instance = make_instance(&entry)?;
    let out = choose(&instance, index).and_then(|pd| query_caps(&instance, pd));
    // SAFETY: nothing created from the instance is alive.
    unsafe { crate::validation::destroy_instance(&instance) };
    out
}

/// The device with this number, or the first that is not a processor.
fn choose(instance: &Instance, index: Option<usize>) -> Result<vk::PhysicalDevice> {
    // SAFETY: instance is valid.
    let pds =
        unsafe { instance.enumerate_physical_devices() }.map_err(vk_err("enumerate devices"))?;
    if pds.is_empty() {
        return Err(Error::NoDevice(
            "the loader lists no physical device".into(),
        ));
    }
    match index {
        Some(i) => pds
            .get(i)
            .copied()
            .ok_or_else(|| Error::NoDevice(format!("no device with index {i}"))),
        None => Ok(pds
            .iter()
            .copied()
            .find(|pd| {
                // SAFETY: handle from the enumeration above.
                unsafe { instance.get_physical_device_properties(*pd) }.device_type
                    != vk::PhysicalDeviceType::CPU
            })
            .unwrap_or(pds[0])),
    }
}

#[path = "device_sparse.rs"]
pub mod sparse;

struct Buf {
    buf: vk::Buffer,
    /// Null for a sparse buffer: its memory belongs to segments.
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
    /// Sparse buffer: the bound ranges (offset, bytes, host mapping).
    bound: Option<Vec<(u64, u64, *mut u8)>>,
}

impl Buf {
    /// Walks the host mappings of `offset..offset + len`; every byte must be
    /// backed by memory.
    fn host(
        &self,
        offset: u64,
        len: usize,
        mut f: impl FnMut(*mut u8, usize, usize),
    ) -> Result<()> {
        let end = offset.checked_add(len as u64).filter(|e| *e <= self.size);
        let Some(end) = end else {
            return Err(Error::Range(format!(
                "host access of {len} bytes at {offset} in a buffer of {}",
                self.size
            )));
        };
        let Some(bound) = &self.bound else {
            if crate::null_driver::only_counted(self.size) {
                f(vec![0u8; len].as_mut_ptr(), 0, len);
                return Ok(());
            }
            // SAFETY: the mapping covers the whole buffer, range checked above.
            f(unsafe { self.ptr.add(offset as usize) }, 0, len);
            return Ok(());
        };
        let mut at = offset;
        while at < end {
            let Some((o, n, p)) = bound.iter().find(|(o, n, _)| at >= *o && at < o + n) else {
                return Err(Error::Range(format!(
                    "host access at byte {at} of a buffer without memory there"
                )));
            };
            let take = (o + n).min(end) - at;
            if p.is_null() {
                // A segment that is only counted ([`crate::null_driver::count_memory`]).
                let mut none = vec![0u8; take as usize];
                f(none.as_mut_ptr(), (at - offset) as usize, take as usize);
                at += take;
                continue;
            }
            // SAFETY: `at` lies inside this mapped range and `take` ends in it.
            f(
                unsafe { p.add((at - o) as usize) },
                (at - offset) as usize,
                take as usize,
            );
            at += take;
        }
        Ok(())
    }
}

/// Where a dispatch takes its workgroup counts from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridSrc {
    /// Counts fixed at recording time.
    Fixed([u32; 3]),
    /// Three `u32` counts read from a buffer when the dispatch executes.
    Indirect {
        /// Buffer holding the counts.
        buffer: BufferId,
        /// Byte offset of the three counts.
        offset: u64,
    },
}

/// One recorded command.
#[derive(Debug, Clone, PartialEq)]
pub enum Cmd {
    /// A compute dispatch.
    Dispatch {
        /// Pipeline to run.
        pipeline: PipelineId,
        /// Buffers for bindings 0..[`BINDINGS`].
        buffers: [BufferId; BINDINGS],
        /// Push constants.
        pc: [u32; PC_WORDS],
        /// Workgroup counts.
        grid: GridSrc,
    },
    /// Makes earlier writes visible to later commands.
    Barrier,
    /// Fills a byte range of a buffer with a 32-bit value.
    Fill {
        /// Target buffer.
        buffer: BufferId,
        /// Byte offset (multiple of 4).
        offset: u64,
        /// Byte count (multiple of 4).
        bytes: u64,
        /// Value written to every word.
        value: u32,
    },
    /// Copies a byte range between buffers on the device, or between two
    /// ranges of one buffer that do not overlap.
    Copy {
        /// Source buffer.
        src: BufferId,
        /// Source byte offset.
        src_offset: u64,
        /// Destination buffer.
        dst: BufferId,
        /// Destination byte offset.
        dst_offset: u64,
        /// Byte count.
        bytes: u64,
    },
    /// Resets queries `first..first + count` of the timestamp pool
    /// ([`Gpu::enable_timestamps`]).
    ResetTimestamps {
        /// First query.
        first: u32,
        /// Number of queries.
        count: u32,
    },
    /// Writes the GPU clock into query `query` of the timestamp pool once
    /// every earlier command of the submission has finished.
    Timestamp {
        /// Query index.
        query: u32,
    },
}

/// A sequence of submissions recorded once and replayed any number of times.
#[derive(Debug)]
pub struct Recorded {
    pub(crate) measured_decode: bool,
    details: Vec<(&'static str, u64, i64)>,
    used: Vec<u32>,
    cbs: Vec<vk::CommandBuffer>,
    fences: Vec<vk::Fence>,
    /// Nanoseconds to expect of each submission; 0: it never ran.
    expected: Vec<std::sync::atomic::AtomicU64>,
    dispatches: Vec<u32>,
    buffers: Vec<BufferId>,
    /// Ranges of sparse buffers its copies and fills use.
    ranges: Vec<(BufferId, u64, u64)>,
    /// Buffer of the guard words, and whether this sequence owns it (longer
    /// than the shared buffer of the device).
    guard: Option<(BufferId, bool)>,
}

impl Recorded {
    /// Nothing recorded; only asks for the guard buffer.
    fn default_guard() -> Recorded {
        Recorded {
            measured_decode: false,
            details: Vec::new(),
            used: Vec::new(),
            cbs: Vec::new(),
            fences: Vec::new(),
            expected: Vec::new(),
            dispatches: Vec::new(),
            buffers: Vec::new(),
            ranges: Vec::new(),
            guard: None,
        }
    }

    /// Number of submissions one replay makes.
    pub fn submissions(&self) -> usize {
        self.cbs.len()
    }

    /// Submission `s` took `ns` nanoseconds.
    fn took(&self, s: usize, ns: u64) {
        let before = self.expected[s].load(Ordering::Relaxed);
        self.expected[s].store(crate::stretch::expect(before, ns), Ordering::Relaxed);
    }

    /// Number of dispatch commands recorded over all submissions.
    pub fn dispatches(&self) -> u32 {
        self.dispatches.iter().sum()
    }
}

/// How [`Gpu::run`] waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunMode {
    /// Submit and wait one submission at a time; every duration is measured.
    Measured,
    /// Submit everything, then wait; only the total is reported (hot path). The limits hold for
    /// every submission all the same: its time is that from the end of the one before to its own.
    Batched,
}

/// A logical device with one compute queue.
///
/// All methods that change state take `&mut self`; the device may be moved
/// to another thread but is used by one thread at a time.
pub struct Gpu {
    _entry: Entry,
    instance: Instance,
    device: Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    dsl: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    dpool: vk::DescriptorPool,
    pcache: vk::PipelineCache,
    caps: Capabilities,
    cfg: DeviceConfig,
    types: MemoryTypes,
    /// Where the free memory of the card is read, if buffers lie in system memory.
    source: Option<crate::headroom::Source>,
    fallbacks: u32,
    pd: vk::PhysicalDevice,
    memory_budget_ext: bool,
    sparse: sparse::Sparse,
    lost: bool,
    /// See [`Gpu::front`].
    front: Front,
    bufs: Vec<Option<Buf>>,
    pipes: Vec<vk::Pipeline>,
    pipe_keys: HashMap<String, PipelineId>,
    /// Digest of the module each pipeline was made from.
    pipe_modules: Vec<u64>,
    pipe_access: Vec<[crate::hazard::Access; BINDINGS]>,
    /// Names of kernels for the messages of the validation layer ([`crate::validation`]).
    names: Option<crate::validation::Names>,
    around: Option<(usize, usize)>,
    admitted: std::collections::BTreeMap<u32, u8>,
    /// The same for a further proof at longer contexts, which starts from nothing: what ran
    /// alone with little work is no evidence for much ([`Gpu::begin_proof`]).
    proving: Option<std::collections::BTreeMap<u32, u8>>,
    check_barriers: bool,
    /// Shared buffer of the guard words (created with the first guarded
    /// sequence), the number of guarded submissions so far, and the start
    /// value of the guard tokens.
    guard: Option<BufferId>,
    guard_count: u32,
    guard_seed: u32,
    guard_faults: u32,
    guard_omit: Option<usize>,
    guard_pipe: Option<PipelineId>,
    sets: HashMap<[BufferId; BINDINGS], vk::DescriptorSet>,
    /// Timestamp query pool and its size ([`Gpu::enable_timestamps`]).
    ts_pool: Option<(vk::QueryPool, u32)>,
    /// The walk over a kernel cache this device was opened for, if any.
    cache_walk: Option<CacheWalk>,
    stirrer: Option<crate::stir::Stirrer>,
    /// Threads that have the driver translate kernels ahead of their use.
    ahead: Option<crate::ahead::Ahead>,
    /// Upper bound of the abort limit, for every change of it.
    abort_bound: AbortBound,
    /// Counters over everything this device ran.
    pub counters: Counters,
    /// Where the time between submissions of writing goes.
    pub(crate) pace: crate::pace::Pace,
}

// SAFETY: every Vulkan object in here is owned by this value and only reached
// through it; Vulkan allows using objects from any thread as long as access
// is externally synchronised, which `&mut self` guarantees. The raw pointers
// are host mappings of memory owned by this value.
unsafe impl Send for Gpu {}

const MAX_SETS: u32 = 4096;

/// Submissions per sequence the shared guard buffer has words for; longer
/// sequences get their own.
const GUARD_SLOTS: u64 = 1024;
/// Guard words per submission: the token the host writes before the replay,
/// the end word (the token, copied by the last command), the start word (the
/// end word of the previous submission, copied by the first command), spare.
const GUARD_WORDS: u64 = 4;
const GUARD_TOKEN: u64 = 0;
const GUARD_END: u64 = 1;
const GUARD_START: u64 = 2;

/// What is left of an expected time after `spent` nanoseconds; `0` stays "not known".
fn still_expected(expected: u64, spent: u128) -> u64 {
    if expected == 0 {
        return 0;
    }
    u64::try_from(u128::from(expected).saturating_sub(spent))
        .unwrap_or(expected)
        .max(1)
}

fn guard_word(submission: usize, which: u64) -> u64 {
    submission as u64 * GUARD_WORDS + which
}

/// FNV-1a over the words of a module: tells two modules of one name apart.
fn module_digest(spirv: &[u32]) -> u64 {
    spirv.iter().fold(0xcbf2_9ce4_8422_2325, |h, w| {
        (h ^ u64::from(*w)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

impl Gpu {
    /// Opens the device chosen by `cfg` and checks the required capabilities.
    pub fn new(cfg: DeviceConfig) -> Result<Gpu> {
        // The bound of the abort limit, before anything can run.
        let abort_bound = AbortBound::from_env()?.and(cfg.max_abort_s);
        let cfg = DeviceConfig {
            abort_s: abort_bound.apply(cfg.abort_s),
            ..cfg
        };
        if crate::null_driver::enabled() && cfg.cache_walk.is_none() {
            return Err(Error::CacheWalk(
                "the driver in use computes nothing: it only opens devices for a walk".into(),
            ));
        }
        let stirrer = match cfg.stir {
            Some(stir) if cfg.cache_walk.is_none() => {
                stir.check().map_err(Error::Plan)?;
                Some(crate::stir::Stirrer::new(stir).map_err(|e| Error::Io(e.to_string()))?)
            }
            _ => None,
        };
        let entry = load_entry()?;
        let instance = make_instance_api(&entry, cfg.cooperative)?;
        match Self::open(&instance, &cfg) {
            Ok(parts) => {
                let (
                    device,
                    queue,
                    pool,
                    dsl,
                    layout,
                    dpool,
                    pcache,
                    caps,
                    types,
                    source,
                    pd,
                    memory_budget_ext,
                    sparse,
                ) = parts;
                Ok(Gpu {
                    names: crate::validation::Names::new(&instance, &device),
                    _entry: entry,
                    instance,
                    device,
                    queue,
                    pool,
                    dsl,
                    layout,
                    dpool,
                    pcache,
                    caps,
                    types,
                    source,
                    fallbacks: 0,
                    pd,
                    memory_budget_ext,
                    sparse,
                    lost: false,
                    front: Front::Kept,
                    bufs: Vec::new(),
                    pipes: Vec::new(),
                    pipe_keys: HashMap::new(),
                    pipe_modules: Vec::new(),
                    pipe_access: Vec::new(),
                    around: None,
                    admitted: Default::default(),
                    proving: None,
                    check_barriers: crate::hazard::enabled(),
                    guard: None,
                    guard_count: 0,
                    guard_faults: 0,
                    guard_omit: None,
                    guard_pipe: None,
                    guard_seed: std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map_or(0x5EED_0001, |d| d.subsec_nanos() ^ d.as_secs() as u32),
                    sets: HashMap::new(),
                    ts_pool: None,
                    stirrer,
                    ahead: None,
                    cache_walk: cfg.cache_walk.clone().map(|device| CacheWalk {
                        device,
                        begun: false,
                        skipped_submissions: 0,
                        not_created: Vec::new(),
                        pipelines: Vec::new(),
                        round: 0,
                        rounds: HashMap::new(),
                        commands: None,
                        uneven: HashMap::new(),
                    }),
                    cfg,
                    abort_bound,
                    counters: Counters::default(),
                    pace: Default::default(),
                })
            }
            Err(e) => {
                // SAFETY: no logical device exists on this path.
                unsafe { crate::validation::destroy_instance(&instance) };
                Err(e)
            }
        }
    }

    #[allow(clippy::type_complexity)]
    fn open(
        instance: &Instance,
        cfg: &DeviceConfig,
    ) -> Result<(
        Device,
        vk::Queue,
        vk::CommandPool,
        vk::DescriptorSetLayout,
        vk::PipelineLayout,
        vk::DescriptorPool,
        vk::PipelineCache,
        Capabilities,
        MemoryTypes,
        Option<crate::headroom::Source>,
        vk::PhysicalDevice,
        bool,
        sparse::Sparse,
    )> {
        let pd = choose(instance, cfg.device_index)?;
        let caps = walk_caps(query_caps(instance, pd)?, cfg.cache_walk.as_ref())?;
        let missing = caps.missing_required_for(cfg.min_buffer_bytes);
        if !missing.is_empty() {
            return Err(Error::Missing(missing.join("; ")));
        }
        // SAFETY: read-only queries on a valid physical device.
        let (qf, mem, dev_exts) = unsafe {
            (
                instance.get_physical_device_queue_family_properties(pd),
                instance.get_physical_device_memory_properties(pd),
                instance
                    .enumerate_device_extension_properties(pd)
                    .map_err(vk_err("device extensions"))?,
            )
        };
        let compute =
            |q: &vk::QueueFamilyProperties| q.queue_flags.contains(vk::QueueFlags::COMPUTE);
        let dedicated = qf
            .iter()
            .position(|q| compute(q) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS));
        let qfi = match (cfg.dedicated_compute_queue, dedicated) {
            (true, Some(i)) => i,
            _ => qf
                .iter()
                .position(compute)
                .ok_or_else(|| Error::NoDevice("no compute queue".into()))?,
        } as u32;

        // SAFETY: handle from the enumeration above.
        let integrated = unsafe { instance.get_physical_device_properties(pd) }.device_type
            == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let types = choose_types(&mem, cfg.memory, integrated)
            .ok_or_else(|| Error::Missing("no host-visible memory type".into()))?;
        // What the card itself reports; the heaps of an integrated GPU are made up.
        let source = dev_exts
            .iter()
            .any(|e| cstr(&e.extension_name) == "VK_EXT_pci_bus_info")
            .then(|| {
                let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
                let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut pci);
                // SAFETY: read-only query; the chained structure lives across the call.
                unsafe { instance.get_physical_device_properties2(pd, &mut props) };
                crate::headroom::Source::of_card(
                    pci.pci_domain,
                    pci.pci_bus,
                    pci.pci_device,
                    pci.pci_function,
                )
            })
            .flatten()
            .filter(|_| types.system);

        let memory_budget_ext = dev_exts
            .iter()
            .any(|e| cstr(&e.extension_name) == "VK_EXT_memory_budget");
        let mut ext_names: Vec<*const c_char> = Vec::new();
        if dev_exts
            .iter()
            .any(|e| cstr(&e.extension_name) == "VK_KHR_portability_subset")
        {
            ext_names.push(c"VK_KHR_portability_subset".as_ptr());
        }
        // Required subgroup sizes per pipeline (experiments with 32-lane
        // waves): enabled when the device offers it; pipelines created with
        // `pipeline` are not affected.
        let size_control = size_control_support(instance, pd, &dev_exts).is_some();
        if size_control {
            ext_names.push(c"VK_EXT_subgroup_size_control".as_ptr());
        }
        let mut size_control_feature =
            vk::PhysicalDeviceSubgroupSizeControlFeatures::default().subgroup_size_control(true);
        // Cooperative matrices with FP16 (rounding class `DeviceF16` of the
        // prefill path): required when asked for.
        let cooperative = cfg.cooperative;
        if cooperative {
            let has_coop = dev_exts
                .iter()
                .any(|e| cstr(&e.extension_name) == "VK_KHR_cooperative_matrix");
            let mut q12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut coop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let mut q2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut q12)
                .push_next(&mut coop);
            // SAFETY: plain query on a live instance and physical device.
            unsafe { instance.get_physical_device_features2(pd, &mut q2) };
            let f16 = q12.shader_float16 == vk::TRUE;
            if !has_coop
                || !f16
                || coop.cooperative_matrix != vk::TRUE
                || q12.vulkan_memory_model != vk::TRUE
            {
                return Err(Error::Missing(format!(
                    "cooperative matrices with FP16 are not available on this device (extension {has_coop}, shaderFloat16 {f16})"
                )));
            }
            ext_names.push(c"VK_KHR_cooperative_matrix".as_ptr());
        }
        if cfg.half_buffers {
            let mut half = vk::PhysicalDeviceVulkan11Features::default();
            let mut q2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut half);
            // SAFETY: plain query on a live instance and physical device.
            unsafe { instance.get_physical_device_features2(pd, &mut q2) };
            if half.storage_buffer16_bit_access != vk::TRUE {
                return Err(Error::Missing(
                    "16-bit values in buffers are not available on this device".into(),
                ));
            }
        }
        let mut half_feature =
            vk::PhysicalDevice16BitStorageFeatures::default().storage_buffer16_bit_access(true);
        let mut coop_feature =
            vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        if cfg.integer_dot {
            let ext = dev_exts
                .iter()
                .any(|e| cstr(&e.extension_name) == "VK_KHR_shader_integer_dot_product");
            let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            let mut groups = vk::PhysicalDeviceSubgroupProperties::default();
            let mut q2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut dot);
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut groups);
            if ext {
                // SAFETY: plain queries on a live instance and physical device; the structures
                // outlive the calls.
                unsafe {
                    instance.get_physical_device_features2(pd, &mut q2);
                    instance.get_physical_device_properties2(pd, &mut p2);
                }
            }
            let need = vk::SubgroupFeatureFlags::BASIC
                | vk::SubgroupFeatureFlags::BALLOT
                | vk::SubgroupFeatureFlags::ARITHMETIC
                | vk::SubgroupFeatureFlags::SHUFFLE;
            if dot.shader_integer_dot_product != vk::TRUE
                || !groups.supported_operations.contains(need)
            {
                return Err(Error::Missing(
                    "the screened output head needs integer dot products and subgroup ballot, arithmetic and shuffle".into(),
                ));
            }
            ext_names.push(c"VK_KHR_shader_integer_dot_product".as_ptr());
        }
        let mut dot_feature = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default()
            .shader_integer_dot_product(true);
        let mut f12_feature = vk::PhysicalDeviceVulkan12Features::default()
            .vulkan_memory_model(true)
            .shader_float16(true);
        let prio = [1.0f32];
        // Buffers whose memory arrives later need a queue that binds it; a
        // family of its own lets that run beside the kernels.
        let sparse_family = cfg
            .sparse_buffers
            .then(|| sparse::family(instance, pd, &qf, qfi))
            .flatten();
        let mut qci = vec![
            vk::DeviceQueueCreateInfo::default()
                .queue_family_index(qfi)
                .queue_priorities(&prio),
        ];
        if let Some(f) = sparse_family.filter(|f| *f != qfi) {
            qci.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(f)
                    .queue_priorities(&prio),
            );
        }
        let features = vk::PhysicalDeviceFeatures::default()
            .sparse_binding(sparse_family.is_some())
            .sparse_residency_buffer(sparse_family.is_some());
        let mut dci = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qci)
            .enabled_features(&features)
            .enabled_extension_names(&ext_names);
        if size_control {
            dci = dci.push_next(&mut size_control_feature);
        }
        if cooperative {
            dci = dci.push_next(&mut coop_feature).push_next(&mut f12_feature);
        }
        if cfg.half_buffers {
            dci = dci.push_next(&mut half_feature);
        }
        if cfg.integer_dot {
            dci = dci.push_next(&mut dot_feature);
        }
        let cache_data = cfg
            .pipeline_cache_file
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .unwrap_or_default();
        // SAFETY: create-info structures outlive the calls; on an error the
        // device (and with it every object created from it) is destroyed.
        unsafe {
            let device = instance
                .create_device(pd, &dci, None)
                .map_err(vk_err("create device"))?;
            let build = || -> Result<_> {
                let queue = device.get_device_queue(qfi, 0);
                let pool = device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default()
                            .queue_family_index(qfi)
                            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                        None,
                    )
                    .map_err(vk_err("command pool"))?;
                let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..BINDINGS as u32)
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
                    .offset(0)
                    .size((PC_WORDS * 4) as u32)];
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
                    .descriptor_count(BINDINGS as u32 * MAX_SETS)];
                let dpool = device
                    .create_descriptor_pool(
                        &vk::DescriptorPoolCreateInfo::default()
                            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                            .max_sets(MAX_SETS)
                            .pool_sizes(&sizes),
                        None,
                    )
                    .map_err(vk_err("descriptor pool"))?;
                let pcache = match device.create_pipeline_cache(
                    &vk::PipelineCacheCreateInfo::default().initial_data(&cache_data),
                    None,
                ) {
                    Ok(c) => c,
                    Err(e) if audit::active() => audit::stop(e),
                    // Stale or foreign cache data: start empty.
                    Err(_) => device
                        .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                        .map_err(vk_err("pipeline cache"))?,
                };
                Ok((queue, pool, dsl, layout, dpool, pcache))
            };
            match build() {
                Ok((queue, pool, dsl, layout, dpool, pcache)) => Ok((
                    device,
                    queue,
                    pool,
                    dsl,
                    layout,
                    dpool,
                    pcache,
                    caps,
                    types,
                    source,
                    pd,
                    memory_budget_ext,
                    sparse::Sparse::new(sparse_family, qfi),
                )),
                Err(e) => {
                    device.destroy_device(None);
                    Err(e)
                }
            }
        }
    }

    /// Capabilities of the opened device.
    pub fn caps(&self) -> &Capabilities {
        &self.caps
    }

    /// The configuration this device was opened with.
    pub fn config(&self) -> &DeviceConfig {
        &self.cfg
    }

    /// Memory type indices in use: for weights and device-side work, the
    /// fallback when an allocation there fails, and for host-exchanged data.
    pub fn memory_types_used(&self) -> (u32, Option<u32>, Option<u32>) {
        let io = self.types.io.filter(|_| self.cfg.io_host_cached);
        (self.types.main, self.types.fallback, io)
    }

    /// Number of buffers that had to use the fallback memory type.
    pub fn fallback_allocations(&self) -> u32 {
        self.fallbacks
    }

    /// Bytes of all live buffers.
    pub fn allocated_bytes(&self) -> u64 {
        self.bufs.iter().flatten().map(|b| b.size).sum()
    }

    /// Whether the device stopped answering (lost, or a submission did not
    /// finish within [`DeviceConfig::fence_timeout_s`]). Nothing can run on
    /// it any more.
    pub fn is_lost(&self) -> bool {
        self.lost
    }

    /// Size, and where the driver reports them (`VK_EXT_memory_budget`),
    /// budget and usage of the heaps the buffers of this device come from
    /// (the memory types for device-side data and its fallback). An integrated
    /// GPU shows one memory as several heaps, so there it is all of them.
    pub fn memory_heaps(&self) -> Vec<HeapState> {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default();
        if self.memory_budget_ext {
            props = props.push_next(&mut budget);
        }
        // SAFETY: read-only query on the physical device this device was
        // created from; the chained structure lives across the call.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.pd, &mut props)
        };
        let mem = props.memory_properties;
        let has_budget = self.memory_budget_ext;
        let mut heaps: Vec<u32> = Vec::new();
        let all = 0..if self.types.system {
            mem.memory_type_count
        } else {
            0
        };
        let used = std::iter::once(self.types.main).chain(self.types.fallback);
        for t in used.chain(all) {
            if let Some(ty) = mem.memory_types.get(t as usize)
                && !heaps.contains(&ty.heap_index)
            {
                heaps.push(ty.heap_index);
            }
        }
        heaps
            .into_iter()
            .map(|h| HeapState {
                heap: h,
                size: mem.memory_heaps[h as usize].size,
                device_local: mem.memory_heaps[h as usize]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                budget: has_budget.then(|| budget.heap_budget[h as usize]),
                usage: has_budget.then(|| budget.heap_usage[h as usize]),
            })
            .collect()
    }

    /// Marks the device lost when a wait or a submission reports that it
    /// stopped answering, and formats the error.
    fn device_err(&mut self, what: &'static str, code: vk::Result) -> Error {
        if matches!(code, vk::Result::ERROR_DEVICE_LOST | vk::Result::TIMEOUT) {
            self.lost = true;
        }
        vk_err(what)(code)
    }

    /// The error of a run that stopped while submissions may be under way. Whatever the reason,
    /// nobody knows when they end: the device counts as lost, and nothing it could use goes back.
    fn unfinished(&mut self, what: &'static str, code: vk::Result) -> Error {
        self.lost = true;
        match vk_err(what)(code) {
            // Whatever the driver said, the caller has to learn what it means.
            Error::Vk { what, code } => Error::Vk {
                what,
                code: format!("{code}: the device was lost"),
            },
            e => e,
        }
    }

    /// Changes the per-submission limits (seconds). The abort limit stays
    /// under the bound the device was opened with ([`AbortBound`]).
    pub fn set_limits(&mut self, budget_s: f64, abort_s: f64) {
        self.cfg.budget_s = budget_s;
        self.cfg.abort_s = self.abort_bound.apply(abort_s);
    }

    /// The upper bound of the abort limit this device was opened with.
    pub fn abort_bound(&self) -> AbortBound {
        self.abort_bound
    }

    /// Sets [`DeviceConfig::all_barriers`] for programs built from now on.
    pub fn set_all_barriers(&mut self, on: bool) {
        self.cfg.all_barriers = on;
    }

    /// The barriers in front of and behind the first group that has the routed experts beside the
    /// projections of a mixer, and their number in the sequence.
    fn around_mixed_experts(&self, submissions: &[Vec<Cmd>]) -> Option<(usize, usize)> {
        let named = |c: &Cmd, part: &str| match c {
            Cmd::Dispatch { pipeline, .. } => {
                let mut keys = self.pipe_keys.iter();
                keys.any(|(k, id)| id == pipeline && k.contains(part))
            }
            _ => false,
        };
        let all = submissions.iter().flatten().collect::<Vec<_>>();
        let groups = all.split(|c| matches!(c, Cmd::Barrier));
        let at = groups.enumerate().find(|(_, g)| {
            g.iter().any(|c| named(c, "expert-pair/")) && g.iter().any(|c| named(c, "/conv-"))
        })?;
        let barriers = all.iter().filter(|c| matches!(c, Cmd::Barrier)).count();
        Some((at.0 - 1, barriers))
    }

    /// With [`DeviceConfig::turned`]: which barrier of its sequence is the one in front of a group
    /// with the routed experts beside the projections of a mixer, and how many there are.
    pub fn around(&self) -> Option<(usize, usize)> {
        self.around
    }

    /// Sets [`DeviceConfig::turned`] for programs built from now on.
    pub fn set_turned(&mut self, to: Turned) {
        self.cfg.turned = to;
    }

    fn buf(&self, b: BufferId) -> Result<&Buf> {
        self.bufs
            .get(b.0 as usize)
            .and_then(|x| x.as_ref())
            .ok_or_else(|| Error::Range(format!("invalid buffer {}", b.0)))
    }

    /// Size of a buffer in bytes.
    pub fn buffer_bytes(&self, b: BufferId) -> Result<u64> {
        Ok(self.buf(b)?.size)
    }

    /// Creates a zero-initialised, host-visible storage buffer in the
    /// memory type chosen for weights and device-side work.
    #[track_caller]
    pub fn create_buffer(&mut self, bytes: u64) -> Result<BufferId> {
        self.alloc(bytes, true, false)
    }

    /// Like [`Gpu::create_buffer`], but the host does not touch the pages:
    /// the content is undefined until something is uploaded. For arena chunks,
    /// so that the CPU never writes pages the device will read at full rate.
    #[track_caller]
    pub fn create_buffer_uninit(&mut self, bytes: u64) -> Result<BufferId> {
        self.alloc(bytes, false, false)
    }

    /// Creates a zero-initialised buffer for data the host exchanges with the
    /// device every pass (see [`DeviceConfig::io_host_cached`]).
    #[track_caller]
    pub fn create_io_buffer(&mut self, bytes: u64) -> Result<BufferId> {
        self.alloc(bytes, true, true)
    }

    /// Refuses a large buffer while the fixed memory still has room for page tables. Nothing
    /// tells afterwards: a buffer the kernel could not map looks like any other.
    fn check_tables(&self, bytes: u64) -> Result<()> {
        use crate::headroom::{LARGE_BUFFER, TABLES_AT_LEAST};
        let free = self.source.as_ref().filter(|_| bytes >= LARGE_BUFFER);
        match free.and_then(|s| s.fixed()) {
            Some(free) if free < TABLES_AT_LEAST + bytes / 512 => Err(Error::Memory(format!(
                "stopped before a buffer of {} MB: only {} MB of the fixed GPU memory are free for page tables. Close other programs that use the GPU, or restart the machine",
                bytes / 1_000_000,
                free / 1_000_000
            ))),
            _ => Ok(()),
        }
    }

    /// Waits for all of `fences` at most `ns` nanoseconds; meanwhile a core stays awake if
    /// asked to ([`DeviceConfig::stir`]).
    ///
    /// # Safety
    /// The fences belong to this device and to submissions made before.
    unsafe fn await_fences(&self, fences: &[vk::Fence], ns: u64) -> ash::prelude::VkResult<()> {
        // SAFETY: passed on from the caller.
        unsafe { self.await_expected(fences, ns, 0) }
    }

    /// [`Gpu::await_fences`] for what took `expected` nanoseconds before
    /// ([`DeviceConfig::final_stretch_us`]).
    ///
    /// # Safety
    /// As there.
    unsafe fn await_expected(
        &self,
        fences: &[vk::Fence],
        ns: u64,
        expected: u64,
    ) -> ash::prelude::VkResult<()> {
        if let Some(s) = &self.stirrer {
            s.work(true);
        }
        let start = Instant::now();
        let lead = u64::from(self.cfg.final_stretch_us) * 1000;
        let r = crate::stretch::wait(
            (expected, lead, ns),
            || start.elapsed().as_nanos() as u64,
            // SAFETY: passed on from the caller.
            |ns| match unsafe { self.device.wait_for_fences(fences, true, ns) } {
                Ok(()) => Ok(true),
                Err(vk::Result::TIMEOUT) => Ok(false),
                Err(e) => Err(e),
            },
            || {
                for f in fences {
                    // SAFETY: as above.
                    if !unsafe { self.device.get_fence_status(*f) }? {
                        return Ok(false);
                    }
                }
                Ok(true)
            },
        );
        if let Some(s) = &self.stirrer {
            s.work(false);
        }
        match r {
            Ok(true) => Ok(()),
            Ok(false) => Err(vk::Result::TIMEOUT),
            Err(e) => Err(e),
        }
    }

    /// Changes [`DeviceConfig::final_stretch_us`]. No result depends on it.
    pub fn set_final_stretch(&mut self, us: u32) {
        self.cfg.final_stretch_us = us;
    }

    /// Waits until `need` more bytes fit into the memory of the machine, at most
    /// [`crate::headroom::WAIT`]; an error that says what is short otherwise. Checks nothing
    /// where the driver of the card reports nothing. `host_margin`: system memory that is left
    /// then ([`crate::headroom::HOST_MARGIN`] or more).
    pub fn wait_for_room(&self, need: u64, host_margin: u64) -> Result<()> {
        crate::null_driver::note_need(need);
        let Some(source) = &self.source else {
            return Ok(());
        };
        crate::headroom::wait_for(
            || source.room(),
            (need, host_margin),
            crate::headroom::WAIT,
            std::thread::sleep,
        )
    }

    /// Where the free memory of the card is read ([`crate::headroom`]).
    pub fn room_source(&self) -> Option<&crate::headroom::Source> {
        self.source.as_ref()
    }

    #[track_caller]
    fn alloc(&mut self, bytes: u64, zero: bool, io: bool) -> Result<BufferId> {
        let size = bytes.max(16).next_multiple_of(16);
        if size > self.caps.max_buffer_bytes() {
            return Err(Error::Range(format!(
                "buffer of {size} bytes exceeds the device limit {}",
                self.caps.max_buffer_bytes()
            )));
        }
        self.check_tables(size)?;
        // SAFETY: standard buffer creation; every handle is checked before use
        // and released again on the error paths.
        let vb = unsafe {
            let buf = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size)
                        .usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::TRANSFER_SRC
                                | vk::BufferUsageFlags::TRANSFER_DST
                                | vk::BufferUsageFlags::INDIRECT_BUFFER,
                        )
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(vk_err("create buffer"))?;
            let req = self.device.get_buffer_memory_requirements(buf);
            let mut mem = Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            if let (true, true, Some(t)) = (io, self.cfg.io_host_cached, self.types.io)
                && req.memory_type_bits & (1 << t) != 0
            {
                mem = self.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(t),
                    None,
                );
                if audit::active()
                    && let Err(e) = mem
                {
                    audit::stop(e)
                }
            }
            if mem.is_err() && req.memory_type_bits & (1 << self.types.main) != 0 {
                mem = self.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(self.types.main),
                    None,
                );
                if audit::active()
                    && let Err(e) = mem
                {
                    audit::stop(e)
                }
            }
            if let (Err(_), Some(fb)) = (&mem, self.types.fallback)
                && req.memory_type_bits & (1 << fb) != 0
            {
                mem = self.device.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(fb),
                    None,
                );
                if audit::active()
                    && let Err(e) = mem
                {
                    audit::stop(e)
                }
                if mem.is_ok() {
                    self.fallbacks += 1;
                }
            }
            let mem = match mem {
                Ok(m) => m,
                Err(e) => {
                    self.device.destroy_buffer(buf, None);
                    return Err(vk_err("allocate buffer memory")(e));
                }
            };
            let bound = self.device.bind_buffer_memory(buf, mem, 0);
            if audit::active()
                && let Err(e) = bound
            {
                audit::stop(e)
            }
            let mapped =
                self.device
                    .map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty());
            match (bound, mapped) {
                (Ok(()), Ok(p)) => {
                    let ptr = p.cast::<u8>();
                    // The memory of the driver that computes nothing is zero as it is; to
                    // write to it would only make the host provide the pages.
                    if zero && !crate::null_driver::enabled() {
                        // Fresh memory has undefined content; work buffers rely on zeros.
                        std::ptr::write_bytes(ptr, 0, size as usize);
                    }
                    Buf {
                        buf,
                        mem,
                        ptr,
                        size,
                        bound: None,
                    }
                }
                (b, m) => {
                    self.device.destroy_buffer(buf, None);
                    self.device.free_memory(mem, None);
                    return Err(vk_err("bind or map buffer")(
                        b.err().or(m.err()).unwrap_or(vk::Result::ERROR_UNKNOWN),
                    ));
                }
            }
        };
        crate::null_driver::note(vb.mem, size, std::panic::Location::caller());
        self.bufs.push(Some(vb));
        Ok(BufferId(self.bufs.len() as u32 - 1))
    }

    /// Destroys a buffer. Recorded sequences that use it become unusable.
    pub fn destroy_buffer(&mut self, b: BufferId) {
        if self.lost {
            // A wait ran out: the device may still use the buffer. Nobody else can any more,
            // and the memory stays until the process ends.
            if let Some(slot) = self.bufs.get_mut(b.0 as usize) {
                *slot = None;
            }
            return;
        }
        let stale: Vec<[BufferId; BINDINGS]> = self
            .sets
            .keys()
            .filter(|k| k.contains(&b))
            .copied()
            .collect();
        // SAFETY: every run waits for its fences, so nothing is pending that
        // could still reference the sets or the buffer.
        unsafe {
            for k in stale {
                if let Some(set) = self.sets.remove(&k)
                    && let Err(e) = self.device.free_descriptor_sets(self.dpool, &[set])
                    && audit::active()
                {
                    audit::stop(e)
                }
            }
            if let Some(vb) = self.bufs.get_mut(b.0 as usize).and_then(Option::take) {
                if vb.bound.is_none() {
                    self.device.unmap_memory(vb.mem);
                }
                self.device.destroy_buffer(vb.buf, None);
                self.device.free_memory(vb.mem, None);
            }
        }
    }

    /// Writes bytes into a buffer through the host mapping.
    pub fn write_bytes(&mut self, b: BufferId, offset: u64, data: &[u8]) -> Result<()> {
        if self.lost {
            // Kernels may still be running and read tables of indices from here: what they
            // have begun with stays as it is.
            return Err(Error::Vk {
                what: "write",
                code: "the device was lost before".into(),
            });
        }
        self.buf(b)?.host(offset, data.len(), |ptr, at, n| {
            // SAFETY: `host` hands out ranges inside live mappings only.
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(at), ptr, n) }
        })
    }

    /// Reads bytes from a buffer through the host mapping.
    pub fn read_bytes(&self, b: BufferId, offset: u64, out: &mut [u8]) -> Result<()> {
        self.buf(b)?.host(offset, out.len(), |ptr, at, n| {
            // SAFETY: `host` hands out ranges inside live mappings only.
            unsafe { std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr().add(at), n) }
        })
    }

    /// Writes 32-bit words at a word offset.
    pub fn write_u32(&mut self, b: BufferId, word: u64, data: &[u32]) -> Result<()> {
        // SAFETY: four plain bytes per word, in the order of this little-endian host
        // (asserted above); the slice lives as long as `data`.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.write_bytes(b, word * 4, bytes)
    }

    /// Reads 32-bit words at a word offset.
    pub fn read_u32(&self, b: BufferId, word: u64, count: usize) -> Result<Vec<u32>> {
        let mut words = vec![0u32; count];
        // SAFETY: the bytes of the words above, borrowed until the call returns; every bit
        // pattern is a word.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), count * 4) };
        self.read_bytes(b, word * 4, bytes)?;
        Ok(words)
    }

    /// Writes floats at a word offset.
    pub fn write_f32(&mut self, b: BufferId, word: u64, data: &[f32]) -> Result<()> {
        // SAFETY: four plain bytes per word, in the order of this little-endian host
        // (asserted above); the slice lives as long as `data`.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        self.write_bytes(b, word * 4, bytes)
    }

    /// Reads floats at a word offset.
    pub fn read_f32(&self, b: BufferId, word: u64, count: usize) -> Result<Vec<f32>> {
        Ok(self
            .read_u32(b, word, count)?
            .into_iter()
            .map(f32::from_bits)
            .collect())
    }

    /// The pipeline made under `key`, if there is one. Asking first spares
    /// the caller the kernel's text and its SPIR-V: a key stands for one
    /// pipeline in [`Gpu::pipeline`] too.
    pub fn known_pipeline(&self, key: &str) -> Option<PipelineId> {
        self.pipe_keys.get(key).copied()
    }

    /// The name a pipeline of `key` is kept under: the key itself, or one with the digest behind
    /// it if the key is taken by another module. `mul_add` changes the products of a loaded
    /// model and leaves their names.
    fn name_for<'a>(&self, key: &'a str, digest: u64) -> std::borrow::Cow<'a, str> {
        match self.pipe_keys.get(key) {
            Some(id) if self.pipe_modules.get(id.0 as usize) != Some(&digest) => {
                format!("{key}#{digest:016x}").into()
            }
            _ => key.into(),
        }
    }

    /// Returns the pipeline for `key` and `spirv`, creating it on first use.
    pub fn pipeline(&mut self, key: &str, spirv: &[u32]) -> Result<PipelineId> {
        if let Some(id) = self
            .pipe_keys
            .get(&*self.name_for(key, module_digest(spirv)))
        {
            return Ok(*id);
        }
        if self.cache_walk.is_some() {
            // A walk over a kernel cache: a kernel this device cannot create
            // is replaced by the empty one and listed (its SPIR-V is in the
            // cache by now, which is what the walk is for; nothing runs).
            return match self.create_pipeline(key, spirv) {
                Ok(id) => Ok(id),
                Err(_) => {
                    if let Some(walk) = &mut self.cache_walk {
                        walk.not_created.push(key.to_string());
                    }
                    self.create_pipeline(key, &EMPTY_KERNEL)
                }
            };
        }
        self.create_pipeline(key, spirv)
    }

    /// The walk over a kernel cache this device was opened for
    /// ([`DeviceConfig::cache_walk`]), with its counters.
    pub fn cache_walk(&self) -> Option<&CacheWalk> {
        self.cache_walk.as_ref()
    }

    /// The kernels that ran alone in both rounds, as counted for the submission at hand.
    fn evidence(&self) -> &std::collections::BTreeMap<u32, u8> {
        match &self.proving {
            Some(book) if audit::phase() < 4 => book,
            _ => &self.admitted,
        }
    }

    /// Whether every kernel of a recording may run in a bundle now.
    pub(crate) fn proven(&self, rec: &Recorded) -> bool {
        !audit::active()
            || rec
                .used
                .iter()
                .all(|id| self.evidence().get(id) == Some(&3))
    }

    /// Begins a further proof: its bundled round takes only kernels that ran alone in both of
    /// its own rounds. Requests in between keep the evidence they had.
    pub fn begin_proof(&mut self) {
        self.proving = Some(Default::default());
    }

    /// Ends it: what it proved counts for requests.
    pub fn end_proof(&mut self) {
        for (id, rounds) in self.proving.take().into_iter().flatten() {
            if rounds == 3 {
                self.admitted.insert(id, 3);
            }
        }
    }

    /// The round of the warm-up that follows, for [`Gpu::unproven`].
    pub fn note_walk_round(&mut self, round: u8) {
        if let Some(walk) = &mut self.cache_walk {
            walk.round = round;
        }
    }

    /// From now on a walk keeps the commands of the chunks it reads, for comparisons between
    /// settings; returns those since the last call.
    pub fn note_chunk_commands(&mut self) -> Vec<String> {
        let walk = self.cache_walk.as_mut();
        let old = walk.and_then(|w| w.commands.replace(Vec::new()));
        old.unwrap_or_default()
    }

    /// Notes the stages of a chunk, if a walk asked for them: kernels by their names, everything
    /// else as recorded, without the estimated times.
    pub(crate) fn note_commands<'a>(
        &mut self,
        stages: impl Iterator<Item = &'a crate::seq::Stage>,
    ) {
        use crate::seq::Stage;
        let Some(walk) = &mut self.cache_walk else {
            return;
        };
        let Some(commands) = &mut walk.commands else {
            return;
        };
        for stage in stages {
            let mut stage = stage.clone();
            let kernel = match &mut stage {
                Stage::Work(w) | Stage::Indirect { work: w, .. } | Stage::Piece { work: w, .. } => {
                    w.seconds_per_unit = 0.0;
                    let id = std::mem::replace(&mut w.pipeline, PipelineId(0));
                    let made = walk.pipelines.get(id.0 as usize);
                    made.map_or("?", |(_, key)| key.as_str())
                }
                _ => "",
            };
            commands.push(format!("{kernel} {stage:?}"));
        }
    }

    /// Forgets the rounds of a walk, for the next proof in it.
    pub fn forget_walk_rounds(&mut self) {
        if let Some(walk) = &mut self.cache_walk {
            walk.rounds.clear();
        }
    }

    /// In a walk: how many pipelines round `used_in` used, and the keys of those that neither
    /// pair of rounds in `alone` ran both times (`r`: rounds `r` and `r + 1`). A device would
    /// stop at these.
    pub fn unproven(&self, used_in: u8, alone: &[u8]) -> (usize, Vec<&str>) {
        let rounds = self.cache_walk.as_ref().map(|w| &w.rounds);
        let last = rounds
            .into_iter()
            .flatten()
            .filter(|(_, r)| **r >> used_in & 1 != 0);
        let proven = |r: u8| alone.iter().any(|first| r >> first & 3 == 3);
        let (mut used, mut missing) = (0, Vec::new());
        for (id, _) in last.inspect(|_| used += 1).filter(|(_, r)| !proven(**r)) {
            let key = self.pipe_keys.iter().find(|(_, p)| p.0 == *id);
            missing.push(key.map_or("?", |(k, _)| k.as_str()));
        }
        (used, missing)
    }

    /// Begins the walk: from here on a run is skipped instead of refused
    /// (see [`CacheWalk`]). An error on a device that was not opened for a
    /// walk: a device that computes never skips a run.
    pub fn begin_cache_walk(&mut self) -> Result<()> {
        match &mut self.cache_walk {
            Some(walk) => {
                walk.begun = true;
                Ok(())
            }
            None => Err(Error::CacheWalk(
                "this device was opened for computing, not for a walk over a kernel cache".into(),
            )),
        }
    }

    /// Keeps the number and the key of a pipeline for the report of a walk.
    fn keep_name(&mut self, key: &str, spirv: &[u32], id: PipelineId) {
        let digest = module_digest(spirv);
        let name = self.name_for(key, digest).into_owned();
        self.pipe_modules.resize(id.0 as usize, 0);
        self.pipe_modules.push(digest);
        if let Some(names) = &mut self.names {
            names.pipeline(self.pipes[id.0 as usize], &name);
        }
        self.pipe_keys.insert(name, id);
    }

    fn note_pipeline(&mut self, key: &str, spirv: &[u32]) {
        if let (Some(walk), Some(number)) = (&mut self.cache_walk, spirv.get(2)) {
            walk.pipelines.push((*number, key.to_string()));
        }
    }

    /// Has the driver translate these modules on threads of their own, until
    /// [`Gpu::finish_ahead`]: a pipeline made from one of them later finds the code in the
    /// pipeline cache. Modules this device was not opened for are left out.
    pub fn make_ahead(&mut self, mut modules: Vec<Vec<u32>>) {
        self.finish_ahead(false);
        modules.retain(|m| {
            audit::supported_module(m, self.cfg.cooperative, self.cfg.half_buffers)
                || (self.cfg.integer_dot && audit::supported_dot_module(m))
        });
        let (device, layout) = (&self.device, self.layout);
        self.ahead = Some(crate::ahead::Ahead::start(
            device,
            layout,
            self.pcache,
            modules,
        ));
    }

    /// Ends [`Gpu::make_ahead`], after `all` modules or as soon as possible.
    pub fn finish_ahead(&mut self, all: bool) -> AheadReport {
        self.ahead
            .take()
            .map_or_else(AheadReport::default, |a| a.finish(all))
    }

    fn create_pipeline(&mut self, key: &str, spirv: &[u32]) -> Result<PipelineId> {
        if audit::active()
            && !audit::supported_module(spirv, self.cfg.cooperative, self.cfg.half_buffers)
            && !(self.cfg.integer_dot && audit::supported_dot_module(spirv))
        {
            audit::stop(format_args!("unsupported module {key}"))
        }
        self.note_pipeline(key, spirv);
        // SAFETY: `spirv` is a complete SPIR-V module produced by the kernel
        // compiler; module and create-info live until the calls return.
        let pipe = unsafe {
            let module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                .map_err(vk_err("shader module"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)];
            let r = self.device.create_compute_pipelines(self.pcache, &ci, None);
            self.device.destroy_shader_module(module, None);
            r.map_err(|(_, e)| vk_err("create compute pipeline")(e))?[0]
        };
        self.pipes.push(pipe);
        self.pipe_access.push(crate::hazard::spirv_access(spirv));
        let id = PipelineId(self.pipes.len() as u32 - 1);
        self.keep_name(key, spirv, id);
        Ok(id)
    }

    /// Whether the matrix instruction does what the kernels of this crate ask of it: FP16
    /// matrices of 16 x 16 with sums in `f32`, held by a subgroup of `lanes` lanes. A driver may
    /// take kernels made for another number without a word: llvmpipe has 8 lanes, and with
    /// kernels for 32 every subgroup works on the wrong tile.
    ///
    /// # Errors
    /// What is missing.
    pub fn check_matrix_instruction(&self, lanes: u32) -> Result<()> {
        offers_lanes(
            self.subgroup_size_range()
                .unwrap_or((self.caps.subgroup_size, self.caps.subgroup_size)),
            lanes,
        )?;
        let query = ash::khr::cooperative_matrix::Instance::new(&self._entry, &self.instance);
        // SAFETY: a plain query on the instance and the physical device of this value.
        let shapes = unsafe { query.get_physical_device_cooperative_matrix_properties(self.pd) }
            .map_err(vk_err("cooperative matrix properties"))?;
        let half = vk::ComponentTypeKHR::FLOAT16;
        let single = vk::ComponentTypeKHR::FLOAT32;
        let offered = shapes.iter().any(|p| {
            (p.m_size, p.n_size, p.k_size) == (16, 16, 16)
                && (p.a_type, p.b_type) == (half, half)
                && (p.c_type, p.result_type) == (single, single)
                && p.scope == vk::ScopeKHR::SUBGROUP
        });
        if offered {
            return Ok(());
        }
        Err(Error::Missing(
            "the matrix kernels need 16 x 16 x 16 products of FP16 with sums in f32".into(),
        ))
    }

    /// Whether the device can keep subnormal FP16 numbers, which the weights of the lean expert
    /// products are made from: without them small weights would become zero, without an error.
    ///
    /// # Errors
    /// The device flushes them or does not say.
    pub fn check_small_f16(&self) -> Result<()> {
        keeps_small(self.caps.keeps_small_f16)
    }

    /// Whether kernels may load and store FP16 numbers of a buffer one by one, and small ones stay.
    ///
    /// # Errors
    /// The device was opened without 16-bit buffers, or its driver flushes subnormal numbers.
    pub fn check_half_buffers(&self) -> Result<()> {
        halves(self.cfg.half_buffers, self.caps.keeps_small_f16)
    }

    /// The subgroup sizes a pipeline may require (`VK_EXT_subgroup_size_control`
    /// for compute), if the device offers it: `(min, max)`.
    pub fn subgroup_size_range(&self) -> Option<(u32, u32)> {
        // SAFETY: read-only query on the physical device of this value.
        let exts = unsafe { self.instance.enumerate_device_extension_properties(self.pd) }
            .map_err(vk_err("subgroup extensions"))
            .ok()?;
        size_control_support(&self.instance, self.pd, &exts)
    }

    /// As [`Gpu::pipeline`], with a required subgroup size (an experiment
    /// with other wave widths; the default pipelines keep the driver's
    /// choice). The key must identify SPIR-V and size together.
    pub fn pipeline_with_subgroup_size(
        &mut self,
        key: &str,
        spirv: &[u32],
        size: u32,
    ) -> Result<PipelineId> {
        if let Some(id) = self
            .pipe_keys
            .get(&*self.name_for(key, module_digest(spirv)))
        {
            return Ok(*id);
        }
        if audit::active()
            && !audit::supported_module(spirv, self.cfg.cooperative, self.cfg.half_buffers)
            && !(self.cfg.integer_dot && audit::supported_dot_module(spirv))
        {
            audit::stop(format_args!("unsupported module {key}"))
        }
        match self.subgroup_size_range() {
            Some((lo, hi)) if (lo..=hi).contains(&size) && size.is_power_of_two() => {}
            other => {
                return Err(Error::Missing(format!(
                    "required subgroup size {size}: the device offers {other:?}"
                )));
            }
        }
        self.note_pipeline(key, spirv);
        // SAFETY: as in `pipeline`; the chained size structure lives until
        // the call returns, and the extension was enabled at device creation
        // (same condition as `subgroup_size_range`).
        let pipe = unsafe {
            let module = self
                .device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                .map_err(vk_err("shader module"))?;
            let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(size);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .push_next(&mut req);
            let ci = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(self.layout)];
            let r = self.device.create_compute_pipelines(self.pcache, &ci, None);
            self.device.destroy_shader_module(module, None);
            r.map_err(|(_, e)| vk_err("create compute pipeline")(e))?[0]
        };
        self.pipes.push(pipe);
        self.pipe_access.push(crate::hazard::spirv_access(spirv));
        let id = PipelineId(self.pipes.len() as u32 - 1);
        self.keep_name(key, spirv, id);
        Ok(id)
    }

    /// Number of pipelines created so far (without the kernel of the
    /// submission guard, which the device creates for itself).
    pub fn pipeline_count(&self) -> usize {
        self.pipes.len() - usize::from(self.guard_pipe.is_some())
    }

    /// Creates the pool of `count` timestamp queries that
    /// [`Cmd::Timestamp`] writes into (once; a later call with a larger
    /// count is an error).
    pub fn enable_timestamps(&mut self, count: u32) -> Result<()> {
        if let Some((_, n)) = self.ts_pool {
            return if count <= n {
                Ok(())
            } else {
                Err(Error::Plan(format!(
                    "timestamp pool holds {n} queries, {count} wanted"
                )))
            };
        }
        // SAFETY: plain object creation on our device.
        let pool = unsafe {
            self.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(count),
                None,
            )
        }
        .map_err(vk_err("create query pool"))?;
        self.ts_pool = Some((pool, count));
        Ok(())
    }
    /// Nanoseconds per timestamp tick.
    pub fn timestamp_period_ns(&self) -> f64 {
        // SAFETY: query of a property of our physical device.
        let props = unsafe { self.instance.get_physical_device_properties(self.pd) };
        f64::from(props.limits.timestamp_period)
    }

    /// Reads timestamp queries `first..first + count` (ticks) of the last
    /// run; waits until they are written.
    pub fn read_timestamps(&self, first: u32, count: u32) -> Result<Vec<u64>> {
        let (pool, n) = self
            .ts_pool
            .ok_or_else(|| Error::Plan("no timestamp pool".into()))?;
        if first.saturating_add(count) > n {
            return Err(Error::Range("timestamp queries beyond the pool".into()));
        }
        let mut out = vec![0u64; count as usize];
        if self.cache_walk.is_some() {
            // Nothing ran, so no timestamp was written: waiting would never end.
            return Ok(out);
        }
        // SAFETY: the range lies in the pool; 64-bit results with wait.
        unsafe {
            self.device.get_query_pool_results(
                pool,
                first,
                &mut out,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .map_err(vk_err("read timestamps"))?;
        Ok(out)
    }

    /// Writes the Vulkan pipeline cache to the configured file, if any.
    pub fn save_pipeline_cache(&self) -> Result<usize> {
        let Some(path) = &self.cfg.pipeline_cache_file else {
            return Ok(0);
        };
        // SAFETY: the cache is a live object of this device.
        let data = unsafe { self.device.get_pipeline_cache_data(self.pcache) }
            .map_err(vk_err("pipeline cache data"))?;
        std::fs::write(path, &data).map_err(|e| Error::Io(e.to_string()))?;
        Ok(data.len())
    }

    fn set_for(&mut self, bufs: [BufferId; BINDINGS]) -> Result<vk::DescriptorSet> {
        if let Some(s) = self.sets.get(&bufs) {
            return Ok(*s);
        }
        let dsls = [self.dsl];
        let mut infos = [[vk::DescriptorBufferInfo::default()]; BINDINGS];
        for (i, b) in bufs.iter().enumerate() {
            infos[i] = [vk::DescriptorBufferInfo::default()
                .buffer(self.buf(*b)?.buf)
                .offset(0)
                .range(vk::WHOLE_SIZE)];
        }
        // SAFETY: pool, layout and buffers are live objects of this device.
        let set = unsafe {
            let set = self
                .device
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(self.dpool)
                        .set_layouts(&dsls),
                )
                .map_err(vk_err("allocate descriptor set"))?[0];
            let writes: Vec<vk::WriteDescriptorSet> = (0..BINDINGS)
                .map(|i| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(&infos[i])
                })
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);
            set
        };
        self.sets.insert(bufs, set);
        Ok(set)
    }

    /// Records one command buffer per submission. Nothing is executed.
    pub(crate) fn half_replay(&self) -> bool {
        audit::half()
    }

    /// Record without a time estimate.
    pub fn record(&mut self, submissions: &[Vec<Cmd>]) -> Result<Recorded> {
        self.record_checked(submissions, false, &[])
    }
    pub(crate) fn timed_record(
        &mut self,
        submissions: &[Vec<Cmd>],
        estimates: &[f64],
    ) -> Result<Recorded> {
        self.record_checked(submissions, false, estimates)
    }

    /// [`Gpu::record`]; `waited`: the submissions are run one at a time
    /// with a wait after each.
    fn record_checked(
        &mut self,
        submissions: &[Vec<Cmd>],
        waited: bool,
        estimates: &[f64],
    ) -> Result<Recorded> {
        if self.check_barriers {
            self.check_barriers(submissions, waited)?;
        }
        let turned;
        let submissions = if self.cfg.turned == Turned::Off {
            submissions
        } else {
            self.around = self
                .around_mixed_experts(submissions)
                .or(self.around.take());
            turned = turn(submissions, self.cfg.turned);
            turned.as_slice()
        };
        let isolated;
        let unpriced = estimates.len() != submissions.len()
            || estimates
                .iter()
                .any(|e| !e.is_finite() || *e < 0. || (audit::half() && *e > 0.075));
        let submissions = if audit::single() || (audit::active() && unpriced) {
            isolated = audit::split(submissions);
            isolated.as_slice()
        } else {
            submissions
        };
        if let Some(walk) = &mut self.cache_walk {
            for c in submissions.iter().flatten() {
                if let Cmd::Dispatch { pipeline, pc, .. } = c {
                    let bits = pc.iter().enumerate().filter(|(_, v)| !v.is_multiple_of(4));
                    let bits = bits.fold(0, |m, (i, _)| m | 1 << i);
                    *walk.uneven.entry(pipeline.0).or_default() |= bits;
                }
            }
        }
        let mut rec = Recorded {
            measured_decode: false,
            expected: submissions.iter().map(|_| Default::default()).collect(),
            details: submissions.iter().map(|v| audit::info(v)).collect(),
            ranges: submissions
                .iter()
                .flatten()
                .flat_map(|c| match c {
                    Cmd::Copy {
                        src,
                        src_offset,
                        dst,
                        dst_offset,
                        bytes,
                    } => vec![(*src, *src_offset, *bytes), (*dst, *dst_offset, *bytes)],
                    Cmd::Fill {
                        buffer,
                        offset,
                        bytes,
                        ..
                    } => vec![(*buffer, *offset, *bytes)],
                    _ => Vec::new(),
                })
                .filter(|(b, _, _)| self.buf(*b).is_ok_and(|b| b.bound.is_some()))
                .collect(),
            used: if audit::active() || self.cache_walk.is_some() {
                submissions
                    .iter()
                    .flatten()
                    .filter_map(|c| match c {
                        Cmd::Dispatch { pipeline, .. } => Some(pipeline.0),
                        _ => None,
                    })
                    .collect()
            } else {
                Vec::new()
            },
            cbs: Vec::new(),
            fences: Vec::new(),
            dispatches: Vec::new(),
            buffers: Vec::new(),
            guard: None,
        };
        let r = self
            .guard_for(submissions.len(), &mut rec)
            .and_then(|()| self.record_into(submissions, &mut rec));
        if let Err(e) = r {
            self.free_recorded(rec);
            return Err(e);
        }
        Ok(rec)
    }

    /// Refuses a command list in which a command reads what an earlier one wrote, or writes what
    /// an earlier one used, without a barrier in between (see [`crate::hazard`]).
    fn check_barriers(&self, submissions: &[Vec<Cmd>], waited: bool) -> Result<()> {
        let all = [crate::hazard::Access {
            read: true,
            write: true,
        }; BINDINGS];
        let access = |p: PipelineId| self.pipe_access.get(p.0 as usize).copied().unwrap_or(all);
        let mut names = vec![""; self.pipes.len()];
        for (key, id) in &self.pipe_keys {
            if let Some(n) = names.get_mut(id.0 as usize) {
                *n = key;
            }
        }
        let name = |p: PipelineId| match names.get(p.0 as usize) {
            Some(n) if !n.is_empty() => (*n).to_owned(),
            _ => format!("pipeline {}", p.0),
        };
        let mut checker = crate::hazard::Checker::new(!crate::hazard::report_only());
        // For tests of the check: it looks at each sequence as if this barrier were not there.
        #[cfg(debug_assertions)]
        let omit = std::env::var("MOE_TEST_OMIT_BARRIER").ok();
        #[cfg(not(debug_assertions))]
        let omit: Option<String> = None;
        let omit = omit.and_then(|v| v.parse::<usize>().ok());
        let mut barriers = 0;
        for (s, cmds) in submissions.iter().enumerate() {
            for (i, c) in cmds.iter().enumerate() {
                if matches!(c, Cmd::Barrier) {
                    barriers += 1;
                    if omit == Some(barriers - 1) {
                        continue;
                    }
                }
                checker.command(s, i, c, &access, &name);
            }
            if waited {
                checker.submission_waited();
            }
        }
        crate::hazard::note_unknown(std::mem::take(&mut checker.unknown));
        if crate::hazard::report_only() {
            for f in &checker.found {
                eprintln!("BARRIER {f}");
            }
            for f in &checker.overwrites {
                eprintln!("BARRIER-OVERWRITE {f}");
            }
            for f in &checker.excused {
                eprintln!("BARRIER-EXCUSED {f}");
            }
            return Ok(());
        }
        let missing = checker.found.len() + checker.overwrites.len();
        match checker.found.first().or(checker.overwrites.first()) {
            None => Ok(()),
            Some(first) => Err(Error::Plan(format!(
                "missing barrier ({missing} in this sequence), first: {first}"
            ))),
        }
    }

    /// Submissions whose guard words were wrong after their fence (each one
    /// ended its run with an error).
    pub fn guard_faults(&self) -> u32 {
        self.guard_faults
    }

    /// Records the next sequences without the end word of submission `s`
    /// (`None`: normal again). Only for tests of the guard itself: a replay
    /// then fails as if that submission had not run to its end.
    #[doc(hidden)]
    pub fn omit_guard_end_for_test(&mut self, s: Option<usize>) {
        self.guard_omit = s;
    }

    /// Chooses the buffer of the guard words of a sequence with `n`
    /// submissions (no guard if the configuration has none).
    fn guard_for(&mut self, n: usize, rec: &mut Recorded) -> Result<()> {
        if !self.cfg.submission_guard || n == 0 {
            return Ok(());
        }
        let bytes = |slots: u64| slots * GUARD_WORDS * 4;
        if n as u64 > GUARD_SLOTS {
            rec.guard = Some((self.create_io_buffer(bytes(n as u64))?, true));
            return Ok(());
        }
        let shared = match self.guard {
            Some(b) => b,
            None => {
                let b = self.create_io_buffer(bytes(GUARD_SLOTS))?;
                self.guard = Some(b);
                b
            }
        };
        rec.guard = Some((shared, false));
        Ok(())
    }

    /// A barrier between everything recorded before and after it.
    fn cmd_barrier(&self, cb: vk::CommandBuffer) {
        // Later commands may also take their workgroup counts from what
        // earlier ones wrote (indirect dispatch).
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE
                    | vk::AccessFlags::INDIRECT_COMMAND_READ,
            )];
        // SAFETY: recording into our own command buffer.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER
                    | vk::PipelineStageFlags::TRANSFER
                    | vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    /// Copies guard word `from` to guard word `to` (word indices) behind a
    /// barrier, so that the copy runs only after everything before it.
    fn cmd_guard_copy(
        &mut self,
        cb: vk::CommandBuffer,
        guard: BufferId,
        from: u64,
        to: u64,
    ) -> Result<()> {
        self.cmd_barrier(cb);
        // A one-invocation dispatch rather than a transfer command: no switch
        // between compute and transfer work inside the submission.
        let pipe = match self.guard_pipe {
            Some(p) => p,
            None => {
                let p = self.pipeline("moe-submission-guard", &crate::guard::GUARD_SPIRV)?;
                self.guard_pipe = Some(p);
                p
            }
        };
        let vp = self.pipes[pipe.0 as usize];
        let set = self.set_for([guard; BINDINGS])?;
        let mut bytes = [0u8; PC_WORDS * 4];
        bytes[4..8].copy_from_slice(&(from as u32).to_ne_bytes());
        bytes[8..12].copy_from_slice(&(to as u32).to_ne_bytes());
        // SAFETY: recording into our own command buffer with live objects;
        // both words lie inside the guard buffer.
        unsafe {
            self.device
                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, vp);
            self.device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            self.device.cmd_push_constants(
                cb,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &bytes,
            );
            self.device.cmd_dispatch(cb, 1, 1, 1);
        }
        Ok(())
    }

    /// Makes everything the device wrote visible to host reads after the
    /// fence (a fence alone does not, by the Vulkan memory model).
    fn cmd_host_barrier(&self, cb: vk::CommandBuffer) {
        let mb = [vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)];
        // SAFETY: recording into our own command buffer.
        unsafe {
            self.device.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &mb,
                &[],
                &[],
            );
        }
    }

    fn record_into(&mut self, submissions: &[Vec<Cmd>], rec: &mut Recorded) -> Result<()> {
        if submissions.is_empty() {
            return Ok(());
        }
        // SAFETY: the pool is a live object of this device.
        rec.cbs = unsafe {
            self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(submissions.len() as u32),
            )
        }
        .map_err(vk_err("allocate command buffers"))?;
        let guard = rec.guard.map(|(g, _)| g);
        if let Some(g) = guard {
            rec.buffers.push(g);
        }
        for (s, (cmds, cb)) in submissions.iter().zip(rec.cbs.clone()).enumerate() {
            // SAFETY: plain object creation.
            let fence = unsafe {
                self.device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
            }
            .map_err(vk_err("create fence"))?;
            rec.fences.push(fence);
            // SAFETY: `cb` was just allocated and is in the initial state.
            unsafe {
                self.device
                    .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
            }
            .map_err(vk_err("begin command buffer"))?;
            // Guard, start: the end word of the previous submission, read
            // only after it (and everything before) is done.
            if let (Some(g), true) = (guard, s > 0) {
                self.cmd_guard_copy(
                    cb,
                    g,
                    guard_word(s - 1, GUARD_END),
                    guard_word(s, GUARD_START),
                )?;
            } else {
                // Every submission starts behind a barrier: the host's wait
                // for the fence of the previous sequence orders the work, but
                // only a barrier makes its writes visible to this one.
                self.cmd_barrier(cb);
            }
            let mut n = 0u32;
            for cmd in cmds {
                match cmd {
                    Cmd::Dispatch {
                        pipeline,
                        buffers,
                        pc,
                        grid,
                    } => {
                        let pipe = *self.pipes.get(pipeline.0 as usize).ok_or_else(|| {
                            Error::Range(format!("invalid pipeline {}", pipeline.0))
                        })?;
                        let set = self.set_for(*buffers)?;
                        rec.buffers.extend_from_slice(buffers);
                        let mut bytes = [0u8; PC_WORDS * 4];
                        for (i, p) in pc.iter().enumerate() {
                            bytes[i * 4..i * 4 + 4].copy_from_slice(&p.to_ne_bytes());
                        }
                        let indirect = match grid {
                            GridSrc::Fixed(_) => None,
                            GridSrc::Indirect { buffer, offset } => {
                                rec.buffers.push(*buffer);
                                Some((self.buf(*buffer)?.buf, *offset))
                            }
                        };
                        if let Some(names) = &self.names {
                            names.begin(cb, pipeline.0);
                        }
                        // SAFETY: recording into our own command buffer with live objects.
                        unsafe {
                            self.device
                                .cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
                            self.device.cmd_bind_descriptor_sets(
                                cb,
                                vk::PipelineBindPoint::COMPUTE,
                                self.layout,
                                0,
                                &[set],
                                &[],
                            );
                            self.device.cmd_push_constants(
                                cb,
                                self.layout,
                                vk::ShaderStageFlags::COMPUTE,
                                0,
                                &bytes,
                            );
                            match (grid, indirect) {
                                (GridSrc::Fixed(g), _) => {
                                    self.device.cmd_dispatch(cb, g[0], g[1], g[2]);
                                }
                                (_, Some((buf, offset))) => {
                                    self.device.cmd_dispatch_indirect(cb, buf, offset);
                                }
                                _ => {}
                            }
                        }
                        if let Some(names) = &self.names {
                            names.end(cb);
                        }
                        n += 1;
                    }
                    Cmd::Barrier => {
                        // Later commands may also take their workgroup counts
                        // from what earlier ones wrote (indirect dispatch).
                        let mb = [vk::MemoryBarrier::default()
                            .src_access_mask(
                                vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                            )
                            .dst_access_mask(
                                vk::AccessFlags::SHADER_READ
                                    | vk::AccessFlags::SHADER_WRITE
                                    | vk::AccessFlags::TRANSFER_READ
                                    | vk::AccessFlags::TRANSFER_WRITE
                                    | vk::AccessFlags::INDIRECT_COMMAND_READ,
                            )];
                        // SAFETY: recording into our own command buffer.
                        unsafe {
                            self.device.cmd_pipeline_barrier(
                                cb,
                                vk::PipelineStageFlags::COMPUTE_SHADER
                                    | vk::PipelineStageFlags::TRANSFER,
                                vk::PipelineStageFlags::COMPUTE_SHADER
                                    | vk::PipelineStageFlags::TRANSFER
                                    | vk::PipelineStageFlags::DRAW_INDIRECT,
                                vk::DependencyFlags::empty(),
                                &mb,
                                &[],
                                &[],
                            );
                        }
                    }
                    Cmd::Fill {
                        buffer,
                        offset,
                        bytes,
                        value,
                    } => {
                        let vb = self.buf(*buffer)?;
                        if offset % 4 != 0 || bytes % 4 != 0 || offset + bytes > vb.size {
                            return Err(Error::Range("fill range".into()));
                        }
                        rec.buffers.push(*buffer);
                        // SAFETY: range checked; buffer has TRANSFER_DST usage.
                        unsafe {
                            self.device
                                .cmd_fill_buffer(cb, vb.buf, *offset, *bytes, *value)
                        };
                    }
                    Cmd::Copy {
                        src,
                        src_offset,
                        dst,
                        dst_offset,
                        bytes,
                    } => {
                        let (s, d) = (self.buf(*src)?, self.buf(*dst)?);
                        // Inside one buffer the two ranges must not overlap.
                        let overlap = src == dst
                            && *src_offset < dst_offset + bytes
                            && *dst_offset < src_offset + bytes;
                        if src_offset + bytes > s.size || dst_offset + bytes > d.size || overlap {
                            return Err(Error::Range("copy range".into()));
                        }
                        rec.buffers.extend_from_slice(&[*src, *dst]);
                        let region = [vk::BufferCopy::default()
                            .src_offset(*src_offset)
                            .dst_offset(*dst_offset)
                            .size(*bytes)];
                        // SAFETY: ranges checked; usages allow transfer.
                        unsafe { self.device.cmd_copy_buffer(cb, s.buf, d.buf, &region) };
                    }
                    Cmd::ResetTimestamps { first, count } => {
                        let (pool, n) = self
                            .ts_pool
                            .ok_or_else(|| Error::Plan("no timestamp pool".into()))?;
                        if first.saturating_add(*count) > n {
                            return Err(Error::Range("timestamp queries beyond the pool".into()));
                        }
                        // SAFETY: range checked, outside a render pass.
                        unsafe { self.device.cmd_reset_query_pool(cb, pool, *first, *count) };
                    }
                    Cmd::Timestamp { query } => {
                        let (pool, n) = self
                            .ts_pool
                            .ok_or_else(|| Error::Plan("no timestamp pool".into()))?;
                        if *query >= n {
                            return Err(Error::Range("timestamp query beyond the pool".into()));
                        }
                        // SAFETY: query index checked; the pool was reset earlier
                        // in the same sequence.
                        unsafe {
                            self.device.cmd_write_timestamp(
                                cb,
                                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                                pool,
                                *query,
                            )
                        };
                    }
                }
            }
            // Guard, end: the token the host wrote for this replay, copied
            // after everything of the submission is done.
            if let (Some(g), false) = (guard, self.guard_omit == Some(s)) {
                self.cmd_guard_copy(cb, g, guard_word(s, GUARD_TOKEN), guard_word(s, GUARD_END))?;
            }
            self.cmd_host_barrier(cb);
            // SAFETY: `cb` is in the recording state.
            unsafe { self.device.end_command_buffer(cb) }.map_err(vk_err("end command buffer"))?;
            rec.dispatches.push(n);
        }
        rec.buffers.sort_by_key(|b| b.0);
        rec.buffers.dedup();
        Ok(())
    }

    /// Releases a recorded sequence.
    pub fn free_recorded(&mut self, rec: Recorded) {
        if self.lost {
            // The commands may still be running: they stay until the process ends.
            return;
        }
        // SAFETY: `run` waits for completion, and after a wait that ran out the device is lost,
        // so nothing is pending.
        unsafe {
            for f in rec.fences {
                self.device.destroy_fence(f, None);
            }
            if !rec.cbs.is_empty() {
                self.device.free_command_buffers(self.pool, &rec.cbs);
            }
        }
        if let Some((g, true)) = rec.guard {
            self.destroy_buffer(g);
        }
    }

    /// Writes fresh tokens for the `n` submissions of a guarded sequence and
    /// sets their end and start words to other values; returns the tokens.
    fn arm_guard(&mut self, g: BufferId, n: usize) -> Result<Vec<u32>> {
        let mut words = vec![0u32; n * GUARD_WORDS as usize];
        let mut tokens = Vec::with_capacity(n);
        for s in 0..n {
            self.guard_count = self.guard_count.wrapping_add(1);
            let token = self.guard_seed ^ self.guard_count.wrapping_mul(0x9E37_79B9);
            let w = &mut words[s * GUARD_WORDS as usize..(s + 1) * GUARD_WORDS as usize];
            w[GUARD_TOKEN as usize] = token;
            w[GUARD_END as usize] = !token;
            w[GUARD_START as usize] = !token;
            tokens.push(token);
        }
        self.write_u32(g, 0, &words)?;
        Ok(tokens)
    }

    /// Checks the guard words of submission `s` after its fence.
    fn check_guard(&mut self, g: BufferId, s: usize, tokens: &[u32]) -> Result<()> {
        let w = self.read_u32(g, guard_word(s, 0), GUARD_WORDS as usize)?;
        let end = w[GUARD_END as usize];
        let start = w[GUARD_START as usize];
        let fault = if end != tokens[s] {
            Some(format!(
                "submission {} of {}: end word {end:08x}, expected {:08x}: the driver reported it complete, but its last command did not run",
                s + 1,
                tokens.len(),
                tokens[s]
            ))
        } else if s > 0 && start != tokens[s - 1] {
            Some(format!(
                "submission {} of {}: start word {start:08x}, expected {:08x}: it did not see the end of the previous submission",
                s + 1,
                tokens.len(),
                tokens[s - 1]
            ))
        } else {
            None
        };
        match fault {
            None => Ok(()),
            Some(code) => {
                self.guard_faults += 1;
                Err(Error::Vk {
                    what: "submission guard",
                    code,
                })
            }
        }
    }

    /// What became of the first submission of the last run, also if the run failed.
    pub(crate) fn front(&self) -> Front {
        self.front
    }

    /// A run is being prepared: nothing of it has been handed over.
    pub(crate) fn not_begun(&mut self) {
        self.front = Front::Kept;
    }

    /// Replays a recorded sequence and waits until it is complete.
    ///
    /// The time measurement is host wall clock around submit and fence wait;
    /// it adds no commands to the sequence. A submission that exceeds the
    /// abort limit ends the run with [`Error::SafetyStop`] (in
    /// [`RunMode::Measured`] the remaining submissions are not sent).
    pub fn run(&mut self, rec: &Recorded, mode: RunMode) -> Result<PassStats> {
        self.run_meanwhile(rec, mode, &mut || {})
    }

    /// Like [`Gpu::run`]; `meanwhile` runs after every submission while the device computes, on
    /// this thread, which would only wait. It has to be short: the wait begins behind it, and its
    /// time counts for the limits like that of the device.
    pub(crate) fn run_meanwhile(
        &mut self,
        rec: &Recorded,
        mode: RunMode,
        meanwhile: &mut dyn FnMut(),
    ) -> Result<PassStats> {
        self.front = Front::Kept;
        for b in &rec.buffers {
            self.buf(*b)?;
        }
        let mut stats = PassStats {
            submissions: rec.cbs.len() as u32,
            dispatches: rec.dispatches(),
            ..PassStats::default()
        };
        if self.lost {
            return Err(Error::Vk {
                what: "run",
                code: "the device was lost before".into(),
            });
        }
        for (b, offset, bytes) in &rec.ranges {
            if !self.has_memory(*b, *offset, *bytes) {
                return Err(Error::Range(format!(
                    "a copy or fill uses {bytes} bytes at {offset} of a buffer without memory there"
                )));
            }
        }
        if let Some(walk) = &mut self.cache_walk
            && !crate::null_driver::takes_submissions()
        {
            // No kernel runs on a device opened for a walk over a kernel cache.
            if !walk.begun {
                return Err(Error::CacheWalk(format!(
                    "the device was opened for a walk over the kernel cache of `{}`: it compiles kernels and runs none",
                    walk.device.name()
                )));
            }
            // The counters follow the plan, as the callers expect of a run;
            // what was skipped is counted in the walk.
            walk.skipped_submissions += rec.cbs.len() as u64;
            meanwhile();
            for id in &rec.used {
                *walk.rounds.entry(*id).or_default() |= 1 << walk.round;
            }
            if mode == RunMode::Measured {
                stats.seconds = vec![0.0; rec.cbs.len()];
            }
            stats.finish(0.0, self.cfg.budget_s);
            self.counters.add_pass(&stats);
            return Ok(stats);
        }
        let guard = rec.guard.map(|(g, _)| g);
        let tokens = match guard {
            Some(g) => self.arm_guard(g, rec.cbs.len())?,
            None => Vec::new(),
        };
        self.front = Front::Unsure;
        let start = Instant::now();
        if audit::active() {
            let phase = audit::phase();
            if phase >= 3
                && let Some(id) = rec
                    .used
                    .iter()
                    .find(|id| self.evidence().get(id) != Some(&3))
            {
                audit::stop(format_args!("pipeline {id} missing isolated evidence"));
            }
            let limit = audit::budget(self.cfg.abort_s, self.cfg.fence_timeout_s);
            if limit == 0 {
                audit::stop("empty deadline")
            }
            if audit::single() && rec.details.iter().any(|(kind, _, _)| *kind == "bundle") {
                audit::stop("unexpected bundle")
            }
            let g = guard.unwrap_or_else(|| audit::stop("missing guard"));
            for (s, (cb, fence)) in rec.cbs.iter().zip(&rec.fences).enumerate() {
                let cbs = [*cb];
                let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
                // SAFETY: recorded, non-pending commands. No cleanup or reuse on uncertain completion.
                self.pace.mark(Mark::Ready);
                let (start_submit, ns, result) = unsafe {
                    let t = Instant::now();
                    let mut result = self.device.queue_submit(self.queue, &si, *fence);
                    if result.is_ok() {
                        self.pace.mark(Mark::Sent);
                        meanwhile();
                        let spent = t.elapsed().as_nanos();
                        let left = u128::from(limit).saturating_sub(spent);
                        let expected = rec.expected[s].load(Ordering::Relaxed);
                        let expected = still_expected(expected, spent);
                        result = self.await_expected(&[*fence], left as u64, expected);
                        self.pace.mark(Mark::Done);
                    }
                    (t, t.elapsed().as_nanos(), result)
                };
                if let Err(e) = result {
                    eprintln!("submit or fence: {e:?}");
                    audit::note(start_submit, ns, limit, rec.details[s], false);
                    audit::stop(e)
                }
                let checked = self.check_guard(g, s, &tokens);
                let expired = ns >= u128::from(limit) || (rec.measured_decode && ns >= 99_000_000);
                if let Err(e) = &checked {
                    eprintln!("guard: {e}")
                }
                audit::note(
                    start_submit,
                    ns,
                    limit,
                    rec.details[s],
                    !expired && checked.is_ok(),
                );
                if expired || checked.is_err() {
                    audit::stop("deadline or guard")
                }
                // SAFETY: the successful wait above confirmed completion.
                if let Err(e) = unsafe { self.device.reset_fences(&[*fence]) } {
                    audit::stop(e)
                }
                if matches!(phase, 1 | 2)
                    && let Ok(id) = u32::try_from(rec.details[s].2)
                {
                    let book = self.proving.as_mut().unwrap_or(&mut self.admitted);
                    *book.entry(id).or_default() |= phase;
                }
                rec.took(s, ns as u64);
                stats.seconds.push(ns as f64 * 1e-9);
            }
            stats.finish(start.elapsed().as_secs_f64(), self.cfg.budget_s);
            self.counters.add_pass(&stats);
            return Ok(stats);
        }
        let wait_ns = (self.cfg.fence_timeout_s.max(0.001) * 1e9) as u64;
        // Longest submission of a batch.
        let mut longest = 0.0f64;
        // SAFETY: command buffers are fully recorded and not pending (the
        // previous run waited for all fences and reset them).
        unsafe {
            match mode {
                RunMode::Measured => {
                    for (s, (cb, fence)) in rec.cbs.iter().zip(&rec.fences).enumerate() {
                        let cbs = [*cb];
                        let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
                        self.pace.mark(Mark::Ready);
                        let t = Instant::now();
                        if let Err(e) = self.device.queue_submit(self.queue, &si, *fence) {
                            return Err(self.device_err("queue submit", e));
                        }
                        self.pace.mark(Mark::Sent);
                        meanwhile();
                        let spent = t.elapsed().as_nanos();
                        let left = u128::from(wait_ns).saturating_sub(spent) as u64;
                        let expected = rec.expected[s].load(Ordering::Relaxed);
                        let expected = still_expected(expected, spent);
                        if let Err(e) = self.await_expected(&[*fence], left, expected) {
                            return Err(self.unfinished("wait for fence", e));
                        }
                        self.pace.mark(Mark::Done);
                        let secs = t.elapsed().as_secs_f64();
                        rec.took(s, (secs * 1e9) as u64);
                        self.device
                            .reset_fences(&[*fence])
                            .map_err(vk_err("reset fence"))?;
                        if let Some(g) = guard {
                            self.check_guard(g, s, &tokens)?;
                        }
                        self.front = Front::Done;
                        let s = secs;
                        stats.seconds.push(s);
                        if s > self.cfg.abort_s {
                            stats.finish(start.elapsed().as_secs_f64(), self.cfg.budget_s);
                            self.counters.add_pass(&stats);
                            return Err(Error::SafetyStop {
                                seconds: s,
                                limit: self.cfg.abort_s,
                            });
                        }
                    }
                }
                RunMode::Batched => {
                    self.pace.mark(Mark::Ready);
                    for (s, (cb, fence)) in rec.cbs.iter().zip(&rec.fences).enumerate() {
                        let cbs = [*cb];
                        let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
                        if let Err(e) = self.device.queue_submit(self.queue, &si, *fence) {
                            if s > 0 {
                                // The ones before are under way.
                                return Err(self.unfinished("queue submit", e));
                            }
                            return Err(self.device_err("queue submit", e));
                        }
                    }
                    self.pace.mark(Mark::Sent);
                    meanwhile();
                    if !rec.fences.is_empty() {
                        // One after the other, as the queue runs them: a pass may take longer
                        // than one submission may, and a long one must not hide among short
                        // ones. All have to end before anything goes back.
                        let mut before = start;
                        for fence in &rec.fences {
                            let spent = before.elapsed().as_nanos();
                            let left = u128::from(wait_ns).saturating_sub(spent) as u64;
                            if let Err(e) = self.await_fences(&[*fence], left) {
                                return Err(self.unfinished("wait for fences", e));
                            }
                            let now = Instant::now();
                            longest = longest.max((now - before).as_secs_f64());
                            before = now;
                        }
                        self.pace.mark(Mark::Done);
                        self.device
                            .reset_fences(&rec.fences)
                            .map_err(vk_err("reset fences"))?;
                    }
                    if let Some(g) = guard {
                        for s in 0..rec.cbs.len() {
                            self.check_guard(g, s, &tokens)?;
                            self.front = Front::Done;
                        }
                    }
                    self.front = Front::Done;
                }
            }
        }
        stats.finish(start.elapsed().as_secs_f64(), self.cfg.budget_s);
        self.counters.add_pass(&stats);
        if mode == RunMode::Batched && longest > self.cfg.abort_s {
            return Err(Error::SafetyStop {
                seconds: longest,
                limit: self.cfg.abort_s,
            });
        }
        Ok(stats)
    }

    /// Records the commands between two programs of [`Gpu::run_joined`]. In front of them the
    /// end word of the program before is kept for the check and then cleared, so that the
    /// program behind them has to write it itself.
    pub(crate) fn record_link(&mut self, cmds: Vec<Cmd>) -> Result<Recorded> {
        let mut all = Vec::new();
        let mut shared = Recorded::default_guard();
        self.guard_for(2, &mut shared)?;
        if let Some((g, _)) = shared.guard {
            all.push(Cmd::Copy {
                src: g,
                src_offset: guard_word(0, GUARD_END) * 4,
                dst: g,
                dst_offset: guard_word(1, GUARD_END) * 4,
                bytes: 4,
            });
            all.push(Cmd::Barrier);
            all.push(Cmd::Fill {
                buffer: g,
                offset: guard_word(0, GUARD_END) * 4,
                bytes: 4,
                value: 0,
            });
        }
        all.extend(cmds);
        let guarded = std::mem::replace(&mut self.cfg.submission_guard, false);
        let rec = self.record_checked(&[all], false, &[1e-4]);
        self.cfg.submission_guard = guarded;
        let rec = rec?;
        if rec.cbs.len() != 1 {
            self.free_recorded(rec);
            return Err(Error::Plan("the link needs one submission".into()));
        }
        Ok(rec)
    }

    /// Hands three recorded sequences over in one submission with one fence, and waits for it
    /// ([`Gpu::record_link`] made the middle one). All limits of [`Gpu::run`] hold for the whole.
    pub(crate) fn run_joined(
        &mut self,
        parts: [&Recorded; 3],
        meanwhile: &mut dyn FnMut(),
    ) -> Result<PassStats> {
        self.front = Front::Kept;
        for part in parts {
            for b in &part.buffers {
                self.buf(*b)?;
            }
            if part.cbs.len() != 1 {
                return Err(Error::Plan("only single submissions are joined".into()));
            }
        }
        let mut stats = PassStats {
            submissions: 1,
            dispatches: parts.iter().map(|p| p.dispatches()).sum(),
            ..PassStats::default()
        };
        if self.lost {
            return Err(Error::Vk {
                what: "run",
                code: "the device was lost before".into(),
            });
        }
        if let Some(walk) = &mut self.cache_walk
            && !crate::null_driver::takes_submissions()
        {
            walk.skipped_submissions += 1;
            meanwhile();
            stats.seconds = vec![0.0];
            stats.finish(0.0, self.cfg.budget_s);
            self.counters.add_pass(&stats);
            return Ok(stats);
        }
        let [first, link, last] = parts;
        let guard = first.guard.map(|(g, _)| g);
        if guard != last.guard.map(|(g, _)| g) {
            return Err(Error::Plan("joined sequences with different guards".into()));
        }
        let tokens = match guard {
            Some(g) => {
                let tokens = self.arm_guard(g, 2)?;
                // The link clears the end word to this value.
                if tokens[0] == 0 {
                    self.arm_guard(g, 2)?
                } else {
                    tokens
                }
            }
            None => Vec::new(),
        };
        let auditing = audit::active();
        if auditing {
            for id in parts.iter().flat_map(|p| &p.used) {
                if self.evidence().get(id) != Some(&3) {
                    audit::stop(format_args!("pipeline {id} missing isolated evidence"));
                }
            }
            if guard.is_none() {
                audit::stop("missing guard")
            }
        }
        let limit = if auditing {
            audit::budget(self.cfg.abort_s, self.cfg.fence_timeout_s)
        } else {
            (self.cfg.fence_timeout_s.max(0.001) * 1e9) as u64
        };
        let cbs = parts.map(|p| p.cbs[0]);
        let si = [vk::SubmitInfo::default().command_buffers(&cbs)];
        let fence = last.fences[0];
        self.front = Front::Unsure;
        self.pace.mark(Mark::Ready);
        let start = Instant::now();
        // SAFETY: recorded command buffers, none pending: every earlier run waited for its
        // fence. The fence is unsignalled.
        let sent = unsafe { self.device.queue_submit(self.queue, &si, fence) };
        if let Err(e) = sent {
            if auditing {
                audit::stop(e)
            }
            return Err(self.device_err("queue submit", e));
        }
        self.pace.mark(Mark::Sent);
        meanwhile();
        let spent = start.elapsed().as_nanos();
        let left = u128::from(limit).saturating_sub(spent) as u64;
        // The link never runs alone: its expected time is that of the whole.
        let expected = still_expected(link.expected[0].load(Ordering::Relaxed), spent);
        // SAFETY: the fence belongs to the submission above.
        let waited = unsafe { self.await_expected(&[fence], left, expected) };
        let ns = start.elapsed().as_nanos();
        if let Err(e) = waited {
            if auditing {
                audit::note(start, ns, limit, last.details[0], false);
                audit::stop(e)
            }
            return Err(self.unfinished("wait for fence", e));
        }
        self.pace.mark(Mark::Done);
        // SAFETY: the wait above confirmed completion.
        unsafe { self.device.reset_fences(&[fence]) }.map_err(vk_err("reset fence"))?;
        let checked = match guard {
            Some(g) => self.check_joined(g, tokens[0]),
            None => Ok(()),
        };
        link.took(0, ns as u64);
        let expired = ns >= u128::from(limit) || ns >= 99_000_000;
        if auditing {
            audit::note(
                start,
                ns,
                limit,
                last.details[0],
                !expired && checked.is_ok(),
            );
            if expired || checked.is_err() {
                audit::stop("deadline or guard")
            }
        }
        checked?;
        self.front = Front::Done;
        let seconds = ns as f64 * 1e-9;
        stats.seconds.push(seconds);
        stats.finish(seconds, self.cfg.budget_s);
        self.counters.add_pass(&stats);
        if seconds > self.cfg.abort_s {
            return Err(Error::SafetyStop {
                seconds,
                limit: self.cfg.abort_s,
            });
        }
        Ok(stats)
    }

    /// Both ends of a joined submission: the one the link kept and the last one.
    fn check_joined(&mut self, g: BufferId, token: u32) -> Result<()> {
        let kept = self.read_u32(g, guard_word(1, GUARD_END), 1)?[0];
        let end = self.read_u32(g, guard_word(0, GUARD_END), 1)?[0];
        if kept == token {
            self.front = Front::Done;
        }
        if kept == token && end == token {
            return Ok(());
        }
        self.guard_faults += 1;
        Err(Error::Vk {
            what: "submission guard",
            code: format!(
                "joined submission: end words {kept:08x} and {end:08x}, expected {token:08x}: the driver reported it complete, but not all of its commands ran"
            ),
        })
    }

    /// Records, runs once (measured) and frees a command list.
    pub fn run_once(&mut self, submissions: &[Vec<Cmd>]) -> Result<PassStats> {
        self.front = Front::Kept;
        let rec = self.record_checked(submissions, true, &[])?;
        let r = self.run(&rec, RunMode::Measured);
        self.free_recorded(rec);
        r
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.finish_ahead(false);
        if self.lost {
            // A device that stopped answering may still be running work that
            // uses these objects: leave them to the process exit, and the
            // library whose code it runs.
            std::mem::forget(self._entry.clone());
            return;
        }
        // SAFETY: orderly teardown of objects this struct owns; the device is
        // idle after wait_idle.
        unsafe {
            if let Err(e) = self.device.device_wait_idle()
                && audit::active()
            {
                audit::stop(e)
            }
            for vb in self.bufs.drain(..).flatten() {
                if vb.bound.is_none() {
                    self.device.unmap_memory(vb.mem);
                }
                self.device.destroy_buffer(vb.buf, None);
                self.device.free_memory(vb.mem, None);
            }
            self.sparse.free_all(&self.device);
            for p in self.pipes.drain(..) {
                self.device.destroy_pipeline(p, None);
            }
            if let Some((pool, _)) = self.ts_pool.take() {
                self.device.destroy_query_pool(pool, None);
            }
            self.device.destroy_pipeline_cache(self.pcache, None);
            self.device.destroy_descriptor_pool(self.dpool, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.dsl, None);
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            crate::validation::destroy_instance(&self.instance);
        }
        audit::complete();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(
        heaps: &[u64],
        types: &[(u32, vk::MemoryPropertyFlags)],
    ) -> vk::PhysicalDeviceMemoryProperties {
        let mut m = vk::PhysicalDeviceMemoryProperties {
            memory_heap_count: heaps.len() as u32,
            memory_type_count: types.len() as u32,
            ..Default::default()
        };
        for (h, &size) in m.memory_heaps.iter_mut().zip(heaps) {
            h.size = size;
        }
        for (t, &(heap_index, property_flags)) in m.memory_types.iter_mut().zip(types) {
            *t = vk::MemoryType {
                property_flags,
                heap_index,
            };
        }
        m
    }

    /// On an integrated GPU no buffer may come from the device-local heap, where the page
    /// tables need the room; elsewhere nothing changes.
    #[test]
    fn an_integrated_gpu_keeps_its_fixed_memory_free() {
        use vk::MemoryPropertyFlags as F;
        let (v, c, w) = (
            F::HOST_VISIBLE | F::HOST_COHERENT,
            F::HOST_CACHED,
            F::DEVICE_LOCAL,
        );
        // As RADV lists an integrated GPU: a third as heap 0, two thirds as heap 1.
        let apu = memory(
            &[39 << 30, 78 << 30],
            &[
                (1, w),
                (1, w),
                (0, v),
                (1, w | v),
                (1, w | v),
                (0, v | c),
                (0, v | c),
            ],
        );
        let auto = choose_types(&apu, MemoryPreference::Auto, true).unwrap();
        let want = MemoryTypes {
            main: 2,
            fallback: None,
            io: Some(5),
            system: true,
        };
        assert_eq!(auto, want);
        let before = choose_types(&apu, MemoryPreference::DeviceLocal, true).unwrap();
        assert_eq!(
            (before.main, before.fallback, before.system),
            (3, Some(5), false)
        );
        // The same list on a card with memory of its own.
        assert_eq!(
            choose_types(&apu, MemoryPreference::Auto, false),
            Some(before)
        );
        // One heap for all: nothing to choose, whatever the device is.
        let one = memory(&[16 << 30], &[(0, w), (0, w | v | c)]);
        let auto = choose_types(&one, MemoryPreference::Auto, true).unwrap();
        assert_eq!((auto.main, auto.system), (1, false));
        let software = memory(&[16 << 30], &[(0, v | c)]);
        assert!(
            !choose_types(&software, MemoryPreference::Auto, true)
                .unwrap()
                .system
        );
        assert_eq!(
            choose_types(&memory(&[1], &[(0, w)]), MemoryPreference::Auto, true),
            None
        );
    }

    /// At the bound, just below, just above: the bound lowers what lies above
    /// it and touches nothing else.
    #[test]
    fn the_abort_bound_only_tightens() {
        let bound = AbortBound::parse(Some("0.3")).unwrap();
        assert_eq!(bound.seconds(), Some(0.3));
        // The default limit, a limit raised for tests, a limit raised for an upload.
        for above in [0.300_000_1, 1.0, 10.0, 120.0, f64::INFINITY, f64::NAN] {
            assert_eq!(bound.apply(above), 0.3, "{above}");
        }
        for at_or_below in [0.3, 0.299_999_9, 0.25, 0.001, 0.0] {
            assert_eq!(bound.apply(at_or_below), at_or_below);
        }
        // Without a bound every limit stays.
        for any in [0.0, 0.3, 1.0, 120.0] {
            assert_eq!(AbortBound::NONE.apply(any), any);
        }
        // Applying it again changes nothing.
        assert_eq!(bound.apply(bound.apply(30.0)), 0.3);
    }

    /// Two bounds: the smaller holds; a bound never widens another.
    #[test]
    fn of_two_abort_bounds_the_smaller_holds() {
        let env = AbortBound::parse(Some("0.3")).unwrap();
        assert_eq!(env.and(None), env);
        assert_eq!(env.and(Some(0.2)).seconds(), Some(0.2));
        assert_eq!(env.and(Some(0.3)).seconds(), Some(0.3));
        assert_eq!(env.and(Some(5.0)).seconds(), Some(0.3));
        assert_eq!(AbortBound::NONE.and(Some(0.2)).seconds(), Some(0.2));
        assert_eq!(AbortBound::NONE.and(None), AbortBound::NONE);
        // A bound that is no positive number of seconds does not count.
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(env.and(Some(bad)), env, "{bad}");
        }
    }

    /// What the variable may hold: nothing, or a positive number of seconds.
    /// Anything else is an error, so that a mistyped bound is never read as
    /// "no bound".
    #[test]
    fn the_abort_bound_of_the_environment_must_be_clear() {
        assert_eq!(AbortBound::parse(None).unwrap(), AbortBound::NONE);
        assert_eq!(AbortBound::parse(Some("")).unwrap(), AbortBound::NONE);
        assert_eq!(AbortBound::parse(Some("  ")).unwrap(), AbortBound::NONE);
        assert_eq!(
            AbortBound::parse(Some(" 0.3 ")).unwrap().seconds(),
            Some(0.3)
        );
        assert_eq!(AbortBound::parse(Some("2")).unwrap().seconds(), Some(2.0));
        assert_eq!(
            AbortBound::parse(Some("1e-3")).unwrap().seconds(),
            Some(0.001)
        );
        for bad in [
            "0", "-0.3", "0,3", "0.3s", "300ms", "nan", "inf", "none", "off",
        ] {
            let e = AbortBound::parse(Some(bad)).unwrap_err();
            assert!(e.to_string().contains(MAX_ABORT_ENV), "{bad}: {e}");
        }
    }
}
