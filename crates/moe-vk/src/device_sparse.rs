//! Buffers whose memory arrives later. A sparse buffer has its full size
//! from the start, so descriptors, recorded programs and word offsets never
//! change; memory is bound to ranges of it in **segments** (one allocation
//! that may back ranges of several buffers) and can be taken back.
//!
//! Where the device has a queue family for binding besides the compute one,
//! [`Gpu::start_segment`] allocates and binds on a thread of its own and the
//! kernels keep running.

use super::{Buf, BufferId, Gpu, HeapState, audit, vk_err};
use crate::error::{Error, Result};
use ash::{Device, Instance, vk};
use std::thread::JoinHandle;

/// Handle of a segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SegmentId(pub u32);

/// A range of a sparse buffer that a segment backs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentPart {
    /// The buffer.
    pub buffer: BufferId,
    /// Byte offset in the buffer.
    pub offset: u64,
    /// Bytes.
    pub bytes: u64,
}

struct Segment {
    mem: vk::DeviceMemory,
    parts: Vec<SegmentPart>,
    bytes: u64,
}

/// The thread of a segment under way hands back its memory and mapping.
struct Made {
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    seconds: [f64; 2],
}
// SAFETY: plain handles and a host mapping, handed over once.
unsafe impl Send for Made {}

/// A segment being allocated.
pub struct SegmentJob {
    thread: JoinHandle<std::result::Result<Made, (&'static str, vk::Result)>>,
    parts: Vec<SegmentPart>,
    bytes: u64,
}

impl SegmentJob {
    /// Whether [`Gpu::finish_segment`] returns without waiting.
    pub fn is_done(&self) -> bool {
        self.thread.is_finished()
    }
}

/// State of the sparse buffers of a device.
pub(super) struct Sparse {
    family: Option<u32>,
    own_family: bool,
    segments: Vec<Option<Segment>>,
    jobs: u32,
    memory_type: Option<u32>,
}

impl Sparse {
    pub(super) fn new(family: Option<u32>, compute: u32) -> Sparse {
        Sparse {
            family,
            own_family: family.is_some_and(|f| f != compute),
            segments: Vec::new(),
            jobs: 0,
            memory_type: None,
        }
    }
    /// SAFETY: the device is idle and the buffers are destroyed.
    pub(super) unsafe fn free_all(&mut self, device: &Device) {
        for s in self.segments.drain(..).flatten() {
            unsafe {
                device.unmap_memory(s.mem);
                device.free_memory(s.mem, None);
            }
        }
    }
}

/// The queue family that binds memory, if the device has sparse buffers:
/// one of its own before the compute family.
pub(super) fn family(
    instance: &Instance,
    pd: vk::PhysicalDevice,
    families: &[vk::QueueFamilyProperties],
    compute: u32,
) -> Option<u32> {
    // SAFETY: read-only query on a valid physical device.
    let f = unsafe { instance.get_physical_device_features(pd) };
    if f.sparse_binding != vk::TRUE || f.sparse_residency_buffer != vk::TRUE {
        return None;
    }
    let binds = |i: &u32| {
        families.get(*i as usize).is_some_and(|q| {
            q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::SPARSE_BINDING)
        })
    };
    (0..families.len() as u32)
        .filter(|i| *i != compute)
        .find(binds)
        .or(Some(compute).filter(binds))
}

/// What [`bind`] names when it gave up waiting: the binding may still be under way.
const WAIT: &str = "wait for segment";

/// Binds (or, with a null memory, unbinds) the parts and waits.
///
/// SAFETY: the queue is not used elsewhere during the call; handles are live.
unsafe fn bind(
    device: &Device,
    queue: vk::Queue,
    parts: &[(vk::Buffer, u64, u64)],
    mem: vk::DeviceMemory,
) -> std::result::Result<(), (&'static str, vk::Result)> {
    let mut at = 0;
    let binds: Vec<vk::SparseMemoryBind> = parts
        .iter()
        .map(|(_, offset, bytes)| {
            let b = vk::SparseMemoryBind::default()
                .resource_offset(*offset)
                .size(*bytes)
                .memory(mem)
                .memory_offset(at);
            if mem != vk::DeviceMemory::null() {
                at += bytes;
            }
            b
        })
        .collect();
    let infos: Vec<vk::SparseBufferMemoryBindInfo> = parts
        .iter()
        .zip(&binds)
        .map(|((buf, _, _), b)| {
            vk::SparseBufferMemoryBindInfo::default()
                .buffer(*buf)
                .binds(std::slice::from_ref(b))
        })
        .collect();
    let info = [vk::BindSparseInfo::default().buffer_binds(&infos)];
    unsafe {
        let fence = device
            .create_fence(&vk::FenceCreateInfo::default(), None)
            .map_err(|e| ("segment fence", e))?;
        let r = device
            .queue_bind_sparse(queue, &info, fence)
            .map_err(|e| ("bind segment", e))
            .and_then(|()| {
                device
                    .wait_for_fences(&[fence], true, 5_000_000_000)
                    .map_err(|e| (WAIT, e))
            });
        // Whatever ended the wait: a binding that is not known to be done may still use the
        // fence.
        if !matches!(r, Err((WAIT, _))) {
            device.destroy_fence(fence, None);
        }
        r
    }
}

impl Gpu {
    /// Whether buffers can exist without memory ([`Gpu::create_sparse_buffer`]).
    pub fn has_sparse_buffers(&self) -> bool {
        self.sparse.family.is_some() && (self.cache_walk.is_none() || crate::null_driver::enabled())
    }

    /// Whether [`Gpu::start_segment`] binds beside running kernels.
    pub fn binds_beside_kernels(&self) -> bool {
        self.sparse.own_family
    }

    /// Memory type for the segments made from now on (`None`: the type of
    /// the weights). For measurements.
    pub fn set_segment_memory_type(&mut self, t: Option<u32>) {
        self.sparse.memory_type = t;
    }

    /// An error once a wait ran out: memory in use can neither move nor go.
    fn answers(&self) -> Result<()> {
        if self.is_lost() {
            return Err(Error::Vk {
                what: "segment",
                code: "the device was lost before".into(),
            });
        }
        Ok(())
    }

    /// Whether a byte range of a buffer has memory. Always for a buffer that is not sparse.
    pub(crate) fn has_memory(&self, b: BufferId, offset: u64, bytes: u64) -> bool {
        let Ok(b) = self.buf(b) else { return false };
        let Some(bound) = &b.bound else { return true };
        let (mut at, end) = (offset, offset + bytes);
        while at < end {
            let Some((o, n, _)) = bound.iter().find(|(o, n, _)| at >= *o && at < o + n) else {
                return false;
            };
            at = o + n;
        }
        true
    }

    /// Bytes of all live segments.
    pub fn segment_bytes(&self) -> u64 {
        self.sparse.segments.iter().flatten().map(|s| s.bytes).sum()
    }

    /// A storage buffer of `bytes` without memory, and the granularity of
    /// the ranges that can get some.
    pub fn create_sparse_buffer(&mut self, bytes: u64) -> Result<(BufferId, u64)> {
        if !self.has_sparse_buffers() {
            return Err(Error::Missing("sparse storage buffers".into()));
        }
        let size = bytes.max(16).next_multiple_of(16);
        if size > self.caps.max_buffer_bytes() {
            return Err(Error::Range(format!(
                "sparse buffer of {size} bytes exceeds the device limit {}",
                self.caps.max_buffer_bytes()
            )));
        }
        // SAFETY: standard buffer creation; the features were enabled.
        let (buf, req) = unsafe {
            let buf = self
                .device
                .create_buffer(
                    &vk::BufferCreateInfo::default()
                        .flags(
                            vk::BufferCreateFlags::SPARSE_BINDING
                                | vk::BufferCreateFlags::SPARSE_RESIDENCY,
                        )
                        .size(size)
                        .usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::TRANSFER_SRC
                                | vk::BufferUsageFlags::TRANSFER_DST,
                        )
                        .sharing_mode(vk::SharingMode::EXCLUSIVE),
                    None,
                )
                .map_err(vk_err("create sparse buffer"))?;
            (buf, self.device.get_buffer_memory_requirements(buf))
        };
        self.bufs.push(Some(Buf {
            buf,
            mem: vk::DeviceMemory::null(),
            ptr: std::ptr::null_mut(),
            size,
            bound: Some(Vec::new()),
        }));
        Ok((BufferId(self.bufs.len() as u32 - 1), req.alignment))
    }

    /// Starts to allocate one segment for `parts` and to bind it. The parts
    /// must be unbound; nothing may use them before
    /// [`Gpu::finish_segment`] returned the segment.
    pub fn start_segment(&mut self, parts: &[SegmentPart]) -> Result<SegmentJob> {
        self.answers()?;
        let family = self
            .sparse
            .family
            .ok_or_else(|| Error::Missing("sparse storage buffers".into()))?;
        let mut raw = Vec::with_capacity(parts.len());
        let mut bits = u32::MAX;
        let mut bytes = 0u64;
        for p in parts {
            let b = self.buf(p.buffer)?;
            // SAFETY: read-only query on a live buffer.
            let req = unsafe { self.device.get_buffer_memory_requirements(b.buf) };
            let clash = b.bound.as_ref().is_none_or(|v| {
                v.iter()
                    .any(|(o, n, _)| p.offset < o + n && *o < p.offset + p.bytes)
            });
            if clash
                || p.bytes == 0
                || p.offset % req.alignment != 0
                || p.bytes % req.alignment != 0
                || p.offset + p.bytes > req.size
            {
                return Err(Error::Range(format!("segment part {p:?} cannot be bound")));
            }
            bits &= req.memory_type_bits;
            bytes += p.bytes;
            raw.push((b.buf, p.offset, p.bytes));
        }
        let mem_type = self.sparse.memory_type.unwrap_or(self.types.main);
        if bytes == 0 || bytes > self.caps.max_memory_allocation_size || bits & (1 << mem_type) == 0
        {
            return Err(Error::Range(format!("segment of {bytes} bytes")));
        }
        let device = self.device.clone();
        let make = move || {
            let t0 = std::time::Instant::now();
            // SAFETY: allocation needs no synchronisation; the queue belongs
            // to one job at a time (`start_segment` runs them in turn, and on
            // the compute family the caller waits for the thread at once).
            unsafe {
                let mem = device
                    .allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(bytes)
                            .memory_type_index(mem_type),
                        None,
                    )
                    .map_err(|e| ("allocate segment", e))?;
                let ptr =
                    match device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) {
                        Ok(p) => p.cast::<u8>(),
                        Err(e) => {
                            device.free_memory(mem, None);
                            return Err(("map segment", e));
                        }
                    };
                let t1 = t0.elapsed().as_secs_f64();
                let queue = device.get_device_queue(family, 0);
                if let Err((what, e)) = bind(&device, queue, &raw, mem) {
                    // After a wait that gave up the driver may still use the memory: it stays.
                    if what != WAIT {
                        device.unmap_memory(mem);
                        device.free_memory(mem, None);
                    }
                    return Err((what, e));
                }
                Ok(Made {
                    mem,
                    ptr,
                    seconds: [t1, t0.elapsed().as_secs_f64() - t1],
                })
            }
        };
        if self.sparse.jobs > 0 {
            return Err(Error::Plan("one segment at a time".into()));
        }
        let thread = std::thread::Builder::new()
            .name("moe-segment".into())
            .spawn(make)
            .map_err(|e| Error::Plan(format!("segment thread: {e}")))?;
        self.sparse.jobs += 1;
        let job = SegmentJob {
            thread,
            parts: parts.to_vec(),
            bytes,
        };
        while !self.sparse.own_family && !job.is_done() {
            // The compute queue binds: nothing else may be submitted.
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        Ok(job)
    }

    /// Waits for a segment and makes its ranges usable. The seconds are
    /// those of the allocation and of the binding.
    #[track_caller]
    pub fn finish_segment(&mut self, job: SegmentJob) -> Result<(SegmentId, [f64; 2])> {
        let made = job
            .thread
            .join()
            .map_err(|_| Error::Plan("segment thread failed".into()))?;
        self.sparse.jobs -= 1;
        let made = match made {
            Ok(m) => m,
            Err((what, e)) => {
                // Refused memory is an answer, everything else a fault.
                let refused = what != WAIT
                    && matches!(
                        e,
                        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
                            | vk::Result::ERROR_OUT_OF_HOST_MEMORY
                    );
                if audit::active() && !refused {
                    audit::stop(e)
                }
                if refused {
                    return Err(Error::Vk {
                        what,
                        code: format!("{e:?}"),
                    });
                }
                return Err(if what == WAIT {
                    self.unfinished(what, e)
                } else {
                    self.device_err(what, e)
                });
            }
        };
        crate::null_driver::note(made.mem, job.bytes, std::panic::Location::caller());
        let counted = crate::null_driver::only_counted(job.bytes);
        let mut at = 0usize;
        for p in &job.parts {
            if let Some(Some(b)) = self.bufs.get_mut(p.buffer.0 as usize)
                && let Some(v) = &mut b.bound
            {
                let ptr = if counted {
                    std::ptr::null_mut()
                } else {
                    // SAFETY: the parts lie one after the other in the mapping.
                    unsafe { made.ptr.add(at) }
                };
                v.push((p.offset, p.bytes, ptr));
            }
            at += p.bytes as usize;
        }
        self.sparse.segments.push(Some(Segment {
            mem: made.mem,
            parts: job.parts,
            bytes: job.bytes,
        }));
        Ok((
            SegmentId(self.sparse.segments.len() as u32 - 1),
            made.seconds,
        ))
    }

    /// Takes the memory of a segment back. Nothing may use its ranges any
    /// more; every run has waited for its fences.
    pub fn drop_segment(&mut self, id: SegmentId) -> Result<()> {
        self.answers()?;
        let family = self
            .sparse
            .family
            .filter(|_| self.sparse.jobs == 0)
            .ok_or_else(|| Error::Plan("a segment is under way".into()))?;
        let seg = self
            .sparse
            .segments
            .get_mut(id.0 as usize)
            .and_then(Option::take)
            .ok_or_else(|| Error::Range(format!("no segment {}", id.0)))?;
        let mut raw = Vec::new();
        for p in &seg.parts {
            if let Some(Some(b)) = self.bufs.get_mut(p.buffer.0 as usize) {
                raw.push((b.buf, p.offset, p.bytes));
                if let Some(v) = &mut b.bound {
                    v.retain(|(o, _, _)| *o != p.offset);
                }
            }
        }
        // SAFETY: no job is under way, `&mut self` excludes submissions, and
        // every earlier submission has finished.
        unsafe {
            let queue = self.device.get_device_queue(family, 0);
            if !raw.is_empty() {
                bind(&self.device, queue, &raw, vk::DeviceMemory::null()).map_err(
                    |(what, e)| {
                        if what == WAIT {
                            self.unfinished(what, e)
                        } else {
                            self.device_err(what, e)
                        }
                    },
                )?;
            }
            self.device.unmap_memory(seg.mem);
            self.device.free_memory(seg.mem, None);
        }
        Ok(())
    }

    /// Every heap of the device with budget and usage, and the memory types
    /// `(index, heap, flags)`.
    pub fn all_heaps(&self) -> (Vec<HeapState>, Vec<(u32, u32, String)>) {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut props = vk::PhysicalDeviceMemoryProperties2::default();
        if self.memory_budget_ext {
            props = props.push_next(&mut budget);
        }
        // SAFETY: read-only query; the chained structure outlives the call.
        unsafe {
            self.instance
                .get_physical_device_memory_properties2(self.pd, &mut props)
        };
        let mem = props.memory_properties;
        let has = self.memory_budget_ext;
        let heaps = (0..mem.memory_heap_count as usize)
            .map(|h| HeapState {
                heap: h as u32,
                size: mem.memory_heaps[h].size,
                device_local: mem.memory_heaps[h]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
                budget: has.then(|| budget.heap_budget[h]),
                usage: has.then(|| budget.heap_usage[h]),
            })
            .collect();
        let types = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .map(|(i, t)| (i as u32, t.heap_index, format!("{:?}", t.property_flags)))
            .collect();
        (heaps, types)
    }

    /// Where `bytes` more should come from: `None` for the memory type of
    /// the weights while its heap has room, else the uncached type of
    /// another heap with room. Both heaps are the same memory on a device
    /// that shares it with the host.
    pub fn roomy_memory_type(&self, bytes: u64) -> Option<u32> {
        const SPARE: u64 = 1 << 30;
        let (heaps, types) = self.all_heaps();
        let heap_of = |t: u32| types.iter().find(|x| x.0 == t).map(|x| x.1);
        let has_room = |h: u32| {
            heaps
                .iter()
                .find(|x| x.heap == h)
                .is_some_and(|x| match (x.budget, x.usage) {
                    (Some(b), Some(u)) => b.saturating_sub(u) >= bytes.saturating_add(SPARE),
                    _ => true,
                })
        };
        let main = heap_of(self.types.main)?;
        if has_room(main) {
            return None;
        }
        self.second_heap_type()
            .filter(|t| heap_of(*t).is_some_and(has_room))
    }

    /// The memory type for everything that arrives after the load: outside
    /// the memory set aside for the device where possible, because the page
    /// tables need that. `None`: the type of the weights.
    pub fn growth_memory_type(&self, bytes: u64) -> Option<u32> {
        if self.types.system {
            // The weights lie there already.
            return None;
        }
        self.roomy_memory_type(bytes)
    }

    /// Whether the heap of memory type `t` has `bytes` and a spare left.
    pub fn type_has_room(&self, t: u32, bytes: u64) -> bool {
        let (heaps, types) = self.all_heaps();
        types
            .iter()
            .find(|x| x.0 == t)
            .and_then(|x| heaps.iter().find(|h| h.heap == x.1))
            .and_then(|h| Some(h.budget?.saturating_sub(h.usage?)))
            .is_some_and(|free| free >= bytes.saturating_add(1 << 30))
    }

    /// The host-visible, coherent, uncached memory type outside the heap of
    /// the weights, if there is one.
    pub fn second_heap_type(&self) -> Option<u32> {
        // SAFETY: read-only query on a valid physical device.
        let mem = unsafe { self.instance.get_physical_device_memory_properties(self.pd) };
        let main = mem.memory_types[self.types.main as usize].heap_index;
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .position(|t| t.heap_index != main && t.property_flags == want)
            .map(|i| i as u32)
    }

    /// Uses memory type `t` for all buffers from now on and returns the one
    /// used before. For measurements of the memory types.
    pub fn set_memory_type(&mut self, t: u32) -> u32 {
        std::mem::replace(&mut self.types.main, t)
    }
}
