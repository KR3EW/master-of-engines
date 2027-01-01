//! A Vulkan driver that computes nothing, inside this process.
//!
//! A walk over the kernels of a device ([`crate::device::CacheWalk`]) runs no
//! kernel, so it needs no device either: this driver answers the queries of
//! [`Gpu::new`](crate::Gpu::new) like the device of a [`WalkIdentity`], hands
//! out host memory that is never written, and accepts pipelines and command
//! buffers without looking at them. It cannot run anything. For tests it can
//! take submissions and answer them as told ([`take_submissions`]). A call of a
//! function that is missing here ends the process with its name.
//!
//! [`enable`] switches the whole process over. A process that did so opens
//! devices for a walk only; [`Gpu::new`](crate::Gpu::new) refuses anything
//! else.

use crate::device::WalkIdentity;
use ash::vk::{self, Handle};
use std::alloc::Layout;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CStr, c_char, c_void};
use std::panic::Location;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

static IDENTITY: OnceLock<WalkIdentity> = OnceLock::new();
static NEXT: AtomicU64 = AtomicU64::new(1);
static ANSWER: AtomicU64 = AtomicU64::new(0);
static UNDER_WAY: AtomicU64 = AtomicU64::new(0);
static GIVEN_BACK: AtomicU64 = AtomicU64::new(0);
/// Allocations of memory that still succeed.
static ALLOCATIONS: AtomicU64 = AtomicU64::new(u64::MAX);

/// How submissions end when this driver takes them ([`take_submissions`]). For tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Answer {
    /// The first wait finds the work done.
    Done = 1,
    /// Waits run out while the work goes on.
    RunsOut = 2,
    /// Work is refused for lack of memory while earlier work is under way.
    Refused = 3,
    /// The wait itself fails for lack of memory; the work goes on.
    WaitFails = 4,
    /// Every submission takes its time, one after the other ([`take_times`]).
    Timed = 5,
}

/// The queue of [`Answer::Timed`].
#[derive(Default)]
struct Queue {
    /// How long the next submissions take; those behind them end at once.
    times: VecDeque<Duration>,
    /// When the last submission ends.
    free_at: Option<Instant>,
    /// When the submission of a fence ends.
    ends: HashMap<u64, Instant>,
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

fn queue<T>(f: impl FnOnce(&mut Queue) -> T) -> T {
    let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
    f(queue.get_or_insert_default())
}

fn timed() -> bool {
    ANSWER.load(Ordering::SeqCst) == Answer::Timed as u64
}

/// Submissions go to this driver from now on, and the next ones take these times, one after the
/// other as on a queue. For tests of the limits.
pub fn take_times(times: &[Duration]) {
    queue(|q| {
        *q = Queue {
            times: times.iter().copied().collect(),
            ..Queue::default()
        }
    });
    take_submissions(Answer::Timed);
}

/// From now on [`Gpu::run`](crate::Gpu::run) hands its work to this driver, which computes
/// nothing, instead of skipping it. For tests of what happens around a submission.
pub fn take_submissions(answer: Answer) {
    ANSWER.store(answer as u64, Ordering::SeqCst);
}

/// Whether submissions go to this driver.
pub(crate) fn takes_submissions() -> bool {
    enabled() && ANSWER.load(Ordering::SeqCst) != 0
}

/// What this driver says whenever it happens.
pub const TOO_EARLY: &str = "null driver: given back too early";

/// Objects given back to this driver while work was under way: a real driver could still be
/// using them.
pub fn given_back_too_early() -> u64 {
    GIVEN_BACK.load(Ordering::SeqCst)
}

fn give_back() {
    if UNDER_WAY.load(Ordering::SeqCst) != 0 {
        GIVEN_BACK.fetch_add(1, Ordering::SeqCst);
        // At once: a process that a check ends has nobody left to ask.
        eprintln!("{TOO_EARLY}");
    }
}

const EXTENSIONS: [&CStr; 4] = [
    c"VK_KHR_cooperative_matrix",
    c"VK_KHR_shader_integer_dot_product",
    c"VK_EXT_subgroup_size_control",
    c"VK_EXT_memory_budget",
];
/// Size of the device-local heap, and what a process may use of it.
const HEAP: u64 = 78_350_934_016;
const BUDGET: u64 = 78_235_795_456;

/// Free system memory while this driver is in use, instead of what the machine has: nothing is
/// allocated, so nothing may depend on the computer a rehearsal happens to run on. More than any
/// plan asks for; whether a plan fits the device is decided by [`BUDGET`]. A test that needs a
/// small machine sets [`crate::backend::memory::GrowOptions::machine`].
pub const FREE_MEMORY: u64 = crate::backend::memory::UNLIMITED;

/// Uses this driver, as the device `identity`, for everything this process
/// opens from now on. The first call decides.
pub fn enable(identity: WalkIdentity) {
    let _ = IDENTITY.set(identity);
}

/// Lets `n` more allocations of memory succeed, then none; `u64::MAX`: all. For tests.
pub fn let_memory_run_out_after(n: u64) {
    ALLOCATIONS.store(n, Ordering::SeqCst);
}

/// Whether memory is only counted ([`count_memory`]).
static COUNTS: AtomicBool = AtomicBool::new(false);
static COUNT: Mutex<Option<Ledger>> = Mutex::new(None);
/// Allocations above this size get no memory while it is counted.
const COUNTED_ONLY: u64 = 4 << 20;

#[derive(Default)]
struct Ledger {
    /// Live allocations: size, and the place in the source that asked.
    live: HashMap<u64, (u64, &'static Location<'static>)>,
    bytes: u64,
    peak: u64,
    at_peak: BTreeMap<String, u64>,
    expected: u64,
}

/// What a backend asked this driver for ([`counted_memory`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counted {
    /// Bytes held now.
    pub now: u64,
    /// Most bytes held at once since the last call.
    pub peak: u64,
    /// The bytes at that moment by the source file and line that asked for them.
    pub at_peak: BTreeMap<String, u64>,
    /// The most a wait for room ([`Gpu::wait_for_room`](crate::Gpu::wait_for_room)) counted as
    /// taken in the end: what was held then and what it asked for besides.
    pub expected: u64,
}

/// From now on every buffer and segment is counted, and large ones get neither memory nor
/// addresses: what the host writes there is forgotten, and it reads zeros. So a start in the
/// shape of a large model takes a few megabytes.
pub fn count_memory() {
    *COUNT.lock().unwrap_or_else(PoisonError::into_inner) = Some(Ledger::default());
    COUNTS.store(true, Ordering::SeqCst);
}

/// What was asked for; the next peak begins with what is held now. `None` without
/// [`count_memory`].
pub fn counted_memory() -> Option<Counted> {
    let mut count = COUNT.lock().unwrap_or_else(PoisonError::into_inner);
    let l = count.as_mut()?;
    let counted = Counted {
        now: l.bytes,
        peak: l.peak,
        at_peak: std::mem::take(&mut l.at_peak),
        expected: std::mem::take(&mut l.expected),
    };
    l.peak = 0;
    l.note_peak();
    Some(counted)
}

impl Ledger {
    fn note_peak(&mut self) {
        if self.bytes <= self.peak {
            return;
        }
        self.peak = self.bytes;
        self.at_peak.clear();
        for (bytes, place) in self.live.values() {
            let file = place.file().rsplit('/').next().unwrap_or_default();
            *self
                .at_peak
                .entry(format!("{file}:{}", place.line()))
                .or_default() += bytes;
        }
    }
}

/// Whether an allocation of `bytes` exists as a number only.
pub(crate) fn only_counted(bytes: u64) -> bool {
    bytes > COUNTED_ONLY && COUNTS.load(Ordering::SeqCst)
}

/// Notes who asked for an allocation.
pub(crate) fn note(mem: vk::DeviceMemory, bytes: u64, place: &'static Location<'static>) {
    if !COUNTS.load(Ordering::SeqCst) {
        return;
    }
    let mut count = COUNT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(l) = count.as_mut() {
        l.live.insert(mem.as_raw(), (bytes, place));
        l.bytes += bytes;
        l.note_peak();
    }
}

/// Notes that somebody waits for room for `need` more bytes.
pub(crate) fn note_need(need: u64) {
    let mut count = COUNT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(l) = count.as_mut() {
        l.expected = l.expected.max(l.bytes + need);
    }
}

/// Whether memory is counted ([`count_memory`]).
pub fn counts_memory() -> bool {
    COUNTS.load(Ordering::SeqCst)
}

fn forget(mem: vk::DeviceMemory) {
    let mut count = COUNT.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(l) = count.as_mut()
        && let Some((bytes, _)) = l.live.remove(&mem.as_raw())
    {
        l.bytes -= bytes;
    }
}

/// Whether [`enable`] was called.
pub fn enabled() -> bool {
    IDENTITY.get().is_some()
}

/// The entry of this driver, if it is in use.
pub(crate) fn entry() -> Option<ash::Entry> {
    IDENTITY.get().map(|_| {
        let functions = ash::StaticFn {
            get_instance_proc_addr: instance_function,
        };
        // SAFETY: every function handed out below has the signature of the
        // Vulkan function of its name; all others are reported as missing.
        unsafe { ash::Entry::from_static_fn(functions) }
    })
}

fn identity() -> &'static WalkIdentity {
    IDENTITY.get_or_init(|| crate::device::WALK_DEVICES[0])
}

fn handle<T: Handle>() -> T {
    T::from_raw(NEXT.fetch_add(1, Ordering::Relaxed))
}

fn text<const N: usize>(s: &str) -> [c_char; N] {
    let mut out = [0; N];
    for (o, b) in out[..N - 1].iter_mut().zip(s.bytes()) {
        *o = b as c_char;
    }
    out
}

/// The usual two calls: the count first, then the items.
unsafe fn list<T: Copy>(items: &[T], count: *mut u32, out: *mut T) -> vk::Result {
    // SAFETY: the caller passes the pointers of a Vulkan enumeration: `count`
    // is valid, and `out` is null or has room for `*count` items.
    unsafe {
        let n = if out.is_null() {
            items.len()
        } else {
            let n = items.len().min(*count as usize);
            std::ptr::copy_nonoverlapping(items.as_ptr(), out, n);
            n
        };
        *count = n as u32;
    }
    vk::Result::SUCCESS
}

/// Calls `f` for every structure of a `pNext` chain.
unsafe fn chain(mut next: *mut c_void, mut f: impl FnMut(vk::StructureType, *mut c_void)) {
    while !next.is_null() {
        // SAFETY: every structure of a chain starts with type and next pointer.
        let base = unsafe { *next.cast::<vk::BaseOutStructure<'_>>() };
        f(base.s_type, next);
        next = base.p_next.cast();
    }
}

fn properties() -> vk::PhysicalDeviceProperties {
    let id = identity();
    let mut p = vk::PhysicalDeviceProperties {
        api_version: vk::make_api_version(0, 1, 4, 0),
        vendor_id: 0x1002,
        device_type: vk::PhysicalDeviceType::INTEGRATED_GPU,
        device_name: text(id.device_name),
        ..Default::default()
    };
    let l = &mut p.limits;
    l.max_storage_buffer_range = u32::MAX;
    l.max_push_constants_size = 256;
    l.max_compute_work_group_count = [u32::MAX, 65535, 65535];
    l.max_compute_work_group_size = [1024; 3];
    l.max_compute_work_group_invocations = 1024;
    l.max_compute_shared_memory_size = id.shared_bytes;
    l.timestamp_period = 10.0;
    p
}

fn memory() -> vk::PhysicalDeviceMemoryProperties {
    let mut m = vk::PhysicalDeviceMemoryProperties {
        memory_type_count: 2,
        memory_heap_count: 2,
        ..Default::default()
    };
    let shared = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    m.memory_types[0].property_flags = shared | vk::MemoryPropertyFlags::DEVICE_LOCAL;
    m.memory_types[1].property_flags = shared | vk::MemoryPropertyFlags::HOST_CACHED;
    m.memory_types[1].heap_index = 1;
    m.memory_heaps[0].size = HEAP;
    m.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
    m.memory_heaps[1].size = HEAP / 2;
    m
}

/// Zero memory that takes room only where something is written. A walk asks for tens of
/// gigabytes and writes a few megabytes. The pages come from the kernel directly and go back
/// to it: `calloc` of glibc and of macOS clears blocks it hands out again by writing to all of
/// them, and macOS keeps the freed ones.
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod pages {
    use std::alloc::Layout;
    use std::ffi::c_void;

    unsafe extern "C" {
        fn mmap(at: *mut c_void, n: usize, prot: i32, flags: i32, fd: i32, off: i64)
        -> *mut c_void;
        fn munmap(at: *mut c_void, n: usize) -> i32;
    }
    const READ_WRITE: i32 = 1 | 2;
    /// Private, anonymous, no swap set aside.
    #[cfg(target_os = "linux")]
    const FLAGS: i32 = 0x02 | 0x20 | 0x4000;
    #[cfg(target_os = "macos")]
    const FLAGS: i32 = 0x02 | 0x1000 | 0x40;

    pub unsafe fn zero_pages(layout: Layout) -> *mut u8 {
        // SAFETY: a new anonymous mapping; it touches no existing memory.
        let p = unsafe {
            mmap(
                std::ptr::null_mut(),
                layout.size(),
                READ_WRITE,
                FLAGS,
                -1,
                0,
            )
        };
        // The call reports an error as address -1.
        if p.addr() == usize::MAX {
            return std::ptr::null_mut();
        }
        p.cast()
    }

    /// # Safety
    /// `p` comes from [`zero_pages`] with the same layout and is not used afterwards.
    pub unsafe fn release(p: *mut u8, layout: Layout) {
        // SAFETY: see above.
        unsafe { munmap(p.cast(), layout.size()) };
    }
}
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
mod pages {
    pub use std::alloc::{alloc_zeroed as zero_pages, dealloc as release};
}
use pages::{release, zero_pages};

/// Defines functions with the calling convention of Vulkan. The arguments are
/// what the specification promises for the function of that name.
macro_rules! functions {
    ($($(#[$m:meta])* $name:ident($($arg:ident: $t:ty),* $(,)?) $(-> $r:ty)? $body:block)*) => {
        $($(#[$m])* unsafe extern "system" fn $name($($arg: $t),*) $(-> $r)? {
            // SAFETY: valid use of the Vulkan function is the caller's duty;
            // the bodies write only through its output pointers.
            #[allow(unused_unsafe)]
            unsafe { $body }
        })*
    };
}

type Host = *const vk::AllocationCallbacks<'static>;

functions! {
    instance_extensions(_layer: *const c_char, count: *mut u32, _out: *mut vk::ExtensionProperties) -> vk::Result {
        *count = 0;
        vk::Result::SUCCESS
    }
    create_instance(_ci: *const c_void, _host: Host, out: *mut vk::Instance) -> vk::Result {
        *out = handle();
        vk::Result::SUCCESS
    }
    physical_devices(_i: vk::Instance, count: *mut u32, out: *mut vk::PhysicalDevice) -> vk::Result {
        list(&[vk::PhysicalDevice::from_raw(1)], count, out)
    }
    get_properties(_p: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties) {
        *out = properties();
    }
    get_properties2(_p: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties2<'static>) {
        (*out).properties = properties();
        let id = identity();
        chain((*out).p_next, |t, p| match t {
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_PROPERTIES => {
                let s = &mut *p.cast::<vk::PhysicalDeviceSubgroupProperties<'_>>();
                s.subgroup_size = id.subgroup_size;
                s.supported_stages = vk::ShaderStageFlags::COMPUTE;
                s.supported_operations = vk::SubgroupFeatureFlags::from_raw(id.subgroup_ops);
            }
            vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES => {
                let s = &mut *p.cast::<vk::PhysicalDeviceMaintenance3Properties<'_>>();
                s.max_memory_allocation_size = u64::from(u32::MAX);
            }
            vk::StructureType::PHYSICAL_DEVICE_DRIVER_PROPERTIES => {
                let s = &mut *p.cast::<vk::PhysicalDeviceDriverProperties<'_>>();
                s.driver_name = text(id.driver_name);
                s.driver_info = text(id.driver_info);
            }
            vk::StructureType::PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES => {
                let s = &mut *p.cast::<vk::PhysicalDeviceFloatControlsProperties<'_>>();
                s.shader_denorm_preserve_float16 = vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES => {
                let s = &mut *p.cast::<vk::PhysicalDeviceSubgroupSizeControlProperties<'_>>();
                s.min_subgroup_size = 32;
                s.max_subgroup_size = 64;
                s.required_subgroup_size_stages = vk::ShaderStageFlags::COMPUTE;
            }
            _ => {}
        });
    }
    get_features2(_p: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures2<'static>) {
        (*out).features.shader_int16 = vk::TRUE;
        (*out).features.shader_int64 = vk::TRUE;
        chain((*out).p_next, |t, p| match t {
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => {
                let f = &mut *p.cast::<vk::PhysicalDeviceVulkan11Features<'_>>();
                f.storage_buffer16_bit_access = vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                let f = &mut *p.cast::<vk::PhysicalDeviceVulkan12Features<'_>>();
                f.storage_buffer8_bit_access = vk::TRUE;
                f.shader_int8 = vk::TRUE;
                f.shader_float16 = vk::TRUE;
                f.vulkan_memory_model = vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
                let f = &mut *p.cast::<vk::PhysicalDeviceVulkan13Features<'_>>();
                f.subgroup_size_control = vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES => {
                let f = &mut *p.cast::<vk::PhysicalDeviceSubgroupSizeControlFeatures<'_>>();
                f.subgroup_size_control = vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES => {
                let f = &mut *p.cast::<vk::PhysicalDeviceShaderIntegerDotProductFeatures<'_>>();
                f.shader_integer_dot_product = vk::TRUE;
            }
            vk::StructureType::PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR => {
                let f = &mut *p.cast::<vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'_>>();
                f.cooperative_matrix = vk::TRUE;
            }
            _ => {}
        });
    }
    get_features(_p: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures) {
        *out = vk::PhysicalDeviceFeatures {
            shader_int16: vk::TRUE,
            shader_int64: vk::TRUE,
            sparse_binding: vk::TRUE,
            sparse_residency_buffer: vk::TRUE,
            ..Default::default()
        };
    }
    /// Segments are host memory like everything else; who uses a range without one is found by
    /// the checks of the backend.
    bind_sparse(_q: vk::Queue, _n: u32, _info: *const c_void, _f: vk::Fence) -> vk::Result {
        UNDER_WAY.fetch_add(1, Ordering::SeqCst);
        vk::Result::SUCCESS
    }
    submit(_q: vk::Queue, n: u32, _s: *const c_void, f: vk::Fence) -> vk::Result {
        let refused = ANSWER.load(Ordering::SeqCst) == Answer::Refused as u64;
        if refused && UNDER_WAY.load(Ordering::SeqCst) > 0 {
            return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        }
        UNDER_WAY.fetch_add(u64::from(n), Ordering::SeqCst);
        if timed() {
            queue(|q| {
                let now = Instant::now();
                let begin = q.free_at.map_or(now, |t| t.max(now));
                let end = begin + q.times.pop_front().unwrap_or_default();
                q.free_at = Some(end);
                q.ends.insert(f.as_raw(), end);
            });
        }
        vk::Result::SUCCESS
    }
    wait_fences(_d: vk::Device, n: u32, f: *const vk::Fence, _all: vk::Bool32, ns: u64) -> vk::Result {
        if timed() {
            let fences = std::slice::from_raw_parts(f, n as usize);
            let end = queue(|q| fences.iter().filter_map(|f| q.ends.get(&f.as_raw()).copied()).max());
            let left = end.map_or(Duration::ZERO, |t| t.saturating_duration_since(Instant::now()));
            let most = Duration::from_nanos(ns);
            std::thread::sleep(left.min(most));
            if left > most {
                return vk::Result::TIMEOUT;
            }
            if queue(|q| q.free_at.is_none_or(|t| t <= Instant::now())) {
                UNDER_WAY.store(0, Ordering::SeqCst);
            }
            return vk::Result::SUCCESS;
        }
        match ANSWER.load(Ordering::SeqCst) {
            a if a == Answer::RunsOut as u64 => vk::Result::TIMEOUT,
            a if a == Answer::WaitFails as u64 => vk::Result::ERROR_OUT_OF_HOST_MEMORY,
            _ => {
                UNDER_WAY.store(0, Ordering::SeqCst);
                vk::Result::SUCCESS
            }
        }
    }
    fence_status(_d: vk::Device, _f: vk::Fence) -> vk::Result {
        // Not yet: whoever only asks has to wait in the end, and gets the answer there.
        vk::Result::NOT_READY
    }
    reset_fences(_d: vk::Device, _n: u32, _f: *const vk::Fence) -> vk::Result {
        vk::Result::SUCCESS
    }
    cooperative_shapes(_p: vk::PhysicalDevice, count: *mut u32, out: *mut vk::CooperativeMatrixPropertiesKHR<'static>) -> vk::Result {
        let shape = vk::CooperativeMatrixPropertiesKHR::default()
            .m_size(16)
            .n_size(16)
            .k_size(16)
            .a_type(vk::ComponentTypeKHR::FLOAT16)
            .b_type(vk::ComponentTypeKHR::FLOAT16)
            .c_type(vk::ComponentTypeKHR::FLOAT32)
            .result_type(vk::ComponentTypeKHR::FLOAT32)
            .scope(vk::ScopeKHR::SUBGROUP);
        list(&[shape], count, out)
    }
    queue_families(_p: vk::PhysicalDevice, count: *mut u32, out: *mut vk::QueueFamilyProperties) {
        let family = vk::QueueFamilyProperties {
            queue_flags: vk::QueueFlags::COMPUTE
                | vk::QueueFlags::TRANSFER
                | vk::QueueFlags::SPARSE_BINDING,
            queue_count: 1,
            timestamp_valid_bits: 64,
            ..Default::default()
        };
        let _ = list(&[family], count, out);
    }
    get_memory(_p: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties) {
        *out = memory();
    }
    get_memory2(_p: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties2<'static>) {
        (*out).memory_properties = memory();
        chain((*out).p_next, |t, p| {
            if t == vk::StructureType::PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT {
                let b = &mut *p.cast::<vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>>();
                b.heap_budget[0] = BUDGET;
                b.heap_budget[1] = BUDGET / 2;
            }
        });
    }
    device_extensions(_p: vk::PhysicalDevice, _layer: *const c_char, count: *mut u32, out: *mut vk::ExtensionProperties) -> vk::Result {
        let all = EXTENSIONS.map(|name| vk::ExtensionProperties {
            extension_name: text(name.to_str().unwrap_or("")),
            spec_version: 1,
        });
        list(&all, count, out)
    }
    create_device(_p: vk::PhysicalDevice, _ci: *const c_void, _host: Host, out: *mut vk::Device) -> vk::Result {
        *out = handle();
        vk::Result::SUCCESS
    }
    get_queue(_d: vk::Device, _family: u32, _index: u32, out: *mut vk::Queue) {
        *out = handle();
    }
    /// Every object without a state of its own: a number.
    create_object(_d: vk::Device, _ci: *const c_void, _host: Host, out: *mut u64) -> vk::Result {
        *out = NEXT.fetch_add(1, Ordering::Relaxed);
        vk::Result::SUCCESS
    }
    destroy_object(_d: vk::Device, _object: u64, _host: Host) {
        give_back();
    }
    destroy_top(_object: u64, _host: Host) {
        give_back();
    }
    create_pipelines(_d: vk::Device, _cache: vk::PipelineCache, n: u32, _ci: *const c_void, _host: Host, out: *mut vk::Pipeline) -> vk::Result {
        for i in 0..n as usize {
            *out.add(i) = handle();
        }
        vk::Result::SUCCESS
    }
    cache_data(_d: vk::Device, _cache: vk::PipelineCache, size: *mut usize, _out: *mut c_void) -> vk::Result {
        *size = 0;
        vk::Result::SUCCESS
    }
    /// The handle of a buffer is its size in units of 16 bytes: nothing else is asked of it.
    create_buffer(_d: vk::Device, ci: *const vk::BufferCreateInfo<'static>, _host: Host, out: *mut vk::Buffer) -> vk::Result {
        *out = vk::Buffer::from_raw((*ci).size.div_ceil(16).max(1));
        vk::Result::SUCCESS
    }
    buffer_requirements(_d: vk::Device, buffer: vk::Buffer, out: *mut vk::MemoryRequirements) {
        *out = vk::MemoryRequirements {
            size: buffer.as_raw() * 16,
            alignment: 16,
            memory_type_bits: 0b11,
        };
    }
    /// Zero pages of the host. They cost memory only where something is written.
    allocate(_d: vk::Device, ci: *const vk::MemoryAllocateInfo<'static>, _host: Host, out: *mut vk::DeviceMemory) -> vk::Result {
        match ALLOCATIONS.load(Ordering::SeqCst) {
            0 => return vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
            u64::MAX => {}
            n => ALLOCATIONS.store(n - 1, Ordering::SeqCst),
        }
        let bytes = (*ci).allocation_size.max(16);
        let backed = if only_counted(bytes) { 16 } else { bytes };
        let Ok(layout) = Layout::from_size_align(backed as usize, 16) else {
            return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        };
        let p = zero_pages(layout);
        if p.is_null() {
            return vk::Result::ERROR_OUT_OF_HOST_MEMORY;
        }
        *out = vk::DeviceMemory::from_raw(Box::into_raw(Box::new((p, layout))) as u64);
        vk::Result::SUCCESS
    }
    free(_d: vk::Device, m: vk::DeviceMemory, _host: Host) {
        give_back();
        if m != vk::DeviceMemory::null() {
            forget(m);
            let (p, layout) = *Box::from_raw(m.as_raw() as *mut (*mut u8, Layout));
            release(p, layout);
        }
    }
    map(_d: vk::Device, m: vk::DeviceMemory, offset: u64, _size: u64, _flags: vk::MemoryMapFlags, out: *mut *mut c_void) -> vk::Result {
        let (p, _) = *(m.as_raw() as *const (*mut u8, Layout));
        *out = p.add(offset as usize).cast();
        vk::Result::SUCCESS
    }
    unmap(_d: vk::Device, _m: vk::DeviceMemory) {}
    bind(_d: vk::Device, _b: vk::Buffer, _m: vk::DeviceMemory, _offset: u64) -> vk::Result {
        vk::Result::SUCCESS
    }
    allocate_sets(_d: vk::Device, ai: *const vk::DescriptorSetAllocateInfo<'static>, out: *mut vk::DescriptorSet) -> vk::Result {
        for i in 0..(*ai).descriptor_set_count as usize {
            *out.add(i) = handle();
        }
        vk::Result::SUCCESS
    }
    free_sets(_d: vk::Device, _pool: vk::DescriptorPool, _n: u32, _sets: *const vk::DescriptorSet) -> vk::Result {
        give_back();
        vk::Result::SUCCESS
    }
    update_sets(_d: vk::Device, _n: u32, _w: *const c_void, _m: u32, _c: *const c_void) {}
    allocate_commands(_d: vk::Device, ai: *const vk::CommandBufferAllocateInfo<'static>, out: *mut vk::CommandBuffer) -> vk::Result {
        for i in 0..(*ai).command_buffer_count as usize {
            *out.add(i) = handle();
        }
        vk::Result::SUCCESS
    }
    free_commands(_d: vk::Device, _pool: vk::CommandPool, _n: u32, _c: *const vk::CommandBuffer) {
        give_back();
    }
    begin(_c: vk::CommandBuffer, _bi: *const c_void) -> vk::Result {
        vk::Result::SUCCESS
    }
    end(_c: vk::CommandBuffer) -> vk::Result {
        vk::Result::SUCCESS
    }
    /// Waits without a limit: afterwards the work is done.
    idle(_d: vk::Device) -> vk::Result {
        UNDER_WAY.store(0, Ordering::SeqCst);
        vk::Result::SUCCESS
    }
    bind_pipeline(_c: vk::CommandBuffer, _at: vk::PipelineBindPoint, _p: vk::Pipeline) {}
    bind_sets(_c: vk::CommandBuffer, _at: vk::PipelineBindPoint, _l: vk::PipelineLayout, _first: u32, _n: u32, _s: *const vk::DescriptorSet, _m: u32, _o: *const u32) {}
    push(_c: vk::CommandBuffer, _l: vk::PipelineLayout, _s: vk::ShaderStageFlags, _offset: u32, _size: u32, _v: *const c_void) {}
    dispatch(_c: vk::CommandBuffer, _x: u32, _y: u32, _z: u32) {}
    dispatch_indirect(_c: vk::CommandBuffer, _b: vk::Buffer, _offset: u64) {}
    copy(_c: vk::CommandBuffer, _from: vk::Buffer, _to: vk::Buffer, _n: u32, _r: *const vk::BufferCopy) {}
    fill(_c: vk::CommandBuffer, _b: vk::Buffer, _offset: u64, _size: u64, _v: u32) {}
    barrier(_c: vk::CommandBuffer, _from: vk::PipelineStageFlags, _to: vk::PipelineStageFlags, _f: vk::DependencyFlags, _n: u32, _m: *const c_void, _bn: u32, _b: *const c_void, _in: u32, _i: *const c_void) {}
    reset_queries(_c: vk::CommandBuffer, _p: vk::QueryPool, _first: u32, _n: u32) {}
    timestamp(_c: vk::CommandBuffer, _s: vk::PipelineStageFlags, _p: vk::QueryPool, _q: u32) {}
    device_function(_d: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
        function(CStr::from_ptr(name))
    }
    instance_function(_i: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
        function(CStr::from_ptr(name))
    }
}

fn function(name: &CStr) -> vk::PFN_vkVoidFunction {
    macro_rules! table {
        ($($vk:literal => $f:ident),* $(,)?) => {
            match name.to_bytes() {
                $($vk => $f as *const (),)*
                _ => return None,
            }
        };
    }
    let f: *const () = table! {
        b"vkGetDeviceProcAddr" => device_function,
        b"vkEnumerateInstanceExtensionProperties" => instance_extensions,
        b"vkCreateInstance" => create_instance,
        b"vkDestroyInstance" => destroy_top,
        b"vkEnumeratePhysicalDevices" => physical_devices,
        b"vkGetPhysicalDeviceProperties" => get_properties,
        b"vkGetPhysicalDeviceProperties2" => get_properties2,
        b"vkGetPhysicalDeviceFeatures2" => get_features2,
        b"vkGetPhysicalDeviceFeatures" => get_features,
        b"vkQueueBindSparse" => bind_sparse,
        b"vkWaitForFences" => wait_fences,
        b"vkQueueSubmit" => submit,
        b"vkResetFences" => reset_fences,
        b"vkGetFenceStatus" => fence_status,
        b"vkGetPhysicalDeviceQueueFamilyProperties" => queue_families,
        b"vkGetPhysicalDeviceMemoryProperties" => get_memory,
        b"vkGetPhysicalDeviceMemoryProperties2" => get_memory2,
        b"vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR" => cooperative_shapes,
        b"vkEnumerateDeviceExtensionProperties" => device_extensions,
        b"vkCreateDevice" => create_device,
        b"vkDestroyDevice" => destroy_top,
        b"vkDeviceWaitIdle" => idle,
        b"vkGetDeviceQueue" => get_queue,
        b"vkCreateCommandPool" => create_object,
        b"vkDestroyCommandPool" => destroy_object,
        b"vkCreateDescriptorSetLayout" => create_object,
        b"vkDestroyDescriptorSetLayout" => destroy_object,
        b"vkCreatePipelineLayout" => create_object,
        b"vkDestroyPipelineLayout" => destroy_object,
        b"vkCreateDescriptorPool" => create_object,
        b"vkDestroyDescriptorPool" => destroy_object,
        b"vkCreatePipelineCache" => create_object,
        b"vkDestroyPipelineCache" => destroy_object,
        b"vkGetPipelineCacheData" => cache_data,
        b"vkCreateShaderModule" => create_object,
        b"vkDestroyShaderModule" => destroy_object,
        b"vkCreateFence" => create_object,
        b"vkDestroyFence" => destroy_object,
        b"vkCreateQueryPool" => create_object,
        b"vkDestroyQueryPool" => destroy_object,
        b"vkCreateComputePipelines" => create_pipelines,
        b"vkDestroyPipeline" => destroy_object,
        b"vkCreateBuffer" => create_buffer,
        b"vkDestroyBuffer" => destroy_object,
        b"vkGetBufferMemoryRequirements" => buffer_requirements,
        b"vkAllocateMemory" => allocate,
        b"vkFreeMemory" => free,
        b"vkMapMemory" => map,
        b"vkUnmapMemory" => unmap,
        b"vkBindBufferMemory" => bind,
        b"vkAllocateDescriptorSets" => allocate_sets,
        b"vkFreeDescriptorSets" => free_sets,
        b"vkUpdateDescriptorSets" => update_sets,
        b"vkAllocateCommandBuffers" => allocate_commands,
        b"vkFreeCommandBuffers" => free_commands,
        b"vkBeginCommandBuffer" => begin,
        b"vkEndCommandBuffer" => end,
        b"vkCmdBindPipeline" => bind_pipeline,
        b"vkCmdBindDescriptorSets" => bind_sets,
        b"vkCmdPushConstants" => push,
        b"vkCmdDispatch" => dispatch,
        b"vkCmdDispatchIndirect" => dispatch_indirect,
        b"vkCmdCopyBuffer" => copy,
        b"vkCmdFillBuffer" => fill,
        b"vkCmdPipelineBarrier" => barrier,
        b"vkCmdResetQueryPool" => reset_queries,
        b"vkCmdWriteTimestamp" => timestamp,
    };
    // SAFETY: `f` is one of the functions above; the loader casts it back to
    // the signature of `name` before calling it.
    Some(unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>(f) })
}
