//! Memory arenas: a few large buffers below 4 GiB each, and a layout plan
//! that places logical tensors into them. A tensor larger than what is left
//! in a buffer continues in the next one; it is only ever cut between whole
//! units (matrix rows, expert records), so a kernel never sees a unit that
//! straddles two buffers.

use crate::device::{BufferId, Cmd, Gpu, PC_WORDS, RunMode};
use crate::error::{Error, Result};
use crate::kernelgen::{KernelKey, TOUCH_UNIT_WORDS};
use crate::kernels::Kernels;
use crate::seq::{Program, Stage, Work};

/// A contiguous piece of a tensor inside one arena chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    /// Index of the chunk (buffer).
    pub chunk: u32,
    /// Byte offset inside the chunk.
    pub offset: u64,
    /// Bytes of this piece.
    pub bytes: u64,
    /// First unit of the tensor stored here.
    pub first_unit: u64,
    /// Number of units stored here.
    pub units: u64,
}

/// Where a logical tensor lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placement {
    /// Name of the tensor.
    pub name: String,
    /// Bytes per unit.
    pub unit_bytes: u64,
    /// Number of units.
    pub units: u64,
    /// The pieces, in unit order.
    pub segments: Vec<Segment>,
}

impl Placement {
    /// Total bytes of the tensor.
    pub fn bytes(&self) -> u64 {
        self.unit_bytes * self.units
    }

    /// The segment that holds `unit`.
    pub fn segment_of(&self, unit: u64) -> Option<(usize, &Segment)> {
        self.segments
            .iter()
            .enumerate()
            .find(|(_, s)| unit >= s.first_unit && unit < s.first_unit + s.units)
    }
}

/// Layout plan for an arena. Pure bookkeeping; nothing is allocated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArenaPlan {
    chunk_limit: u64,
    align: u64,
    used: Vec<u64>,
    placements: Vec<Placement>,
}

impl ArenaPlan {
    /// Creates a plan with chunks of at most `chunk_limit` bytes; every
    /// segment starts at a multiple of `align` (a multiple of 16).
    pub fn new(chunk_limit: u64, align: u64) -> Result<ArenaPlan> {
        if align == 0
            || !align.is_multiple_of(16)
            || chunk_limit < align
            || chunk_limit > u64::from(u32::MAX)
        {
            return Err(Error::Plan(format!(
                "arena: chunk limit {chunk_limit} and alignment {align} are not usable (alignment must be a multiple of 16, chunks below 4 GiB)"
            )));
        }
        Ok(ArenaPlan {
            chunk_limit: chunk_limit / align * align,
            align,
            used: Vec::new(),
            placements: Vec::new(),
        })
    }

    /// A plan for a device: chunks as large as the device allows (capped
    /// below 4 GiB), segments aligned to 2 MiB.
    pub fn for_device(caps: &crate::device::Capabilities) -> Result<ArenaPlan> {
        ArenaPlan::new(caps.max_buffer_bytes(), 2 << 20)
    }

    /// Places a tensor of `units` units of `unit_bytes` bytes (a multiple of
    /// 4) and returns its index. A tensor that fits into one chunk is never
    /// split; a larger one is spread over fresh chunks in whole units.
    pub fn place(&mut self, name: &str, units: u64, unit_bytes: u64) -> Result<usize> {
        if unit_bytes == 0 || !unit_bytes.is_multiple_of(4) || units == 0 {
            return Err(Error::Plan(format!(
                "arena: tensor `{name}` needs a unit size that is a positive multiple of 4 and at least one unit"
            )));
        }
        if unit_bytes > self.chunk_limit {
            return Err(Error::Plan(format!(
                "arena: one unit of `{name}` ({unit_bytes} bytes) exceeds the chunk limit {}",
                self.chunk_limit
            )));
        }
        let total = units
            .checked_mul(unit_bytes)
            .ok_or_else(|| Error::Plan(format!("arena: size of `{name}` overflows")))?;
        let mut segments = Vec::new();
        if total <= self.chunk_limit {
            let fit = self
                .used
                .iter()
                .position(|u| u.next_multiple_of(self.align) + total <= self.chunk_limit);
            let chunk = fit.unwrap_or_else(|| {
                self.used.push(0);
                self.used.len() - 1
            });
            let offset = self.used[chunk].next_multiple_of(self.align);
            self.used[chunk] = offset + total;
            segments.push(Segment {
                chunk: chunk as u32,
                offset,
                bytes: total,
                first_unit: 0,
                units,
            });
        } else {
            let per_chunk = self.chunk_limit / unit_bytes;
            let mut first = 0u64;
            while first < units {
                let n = per_chunk.min(units - first);
                self.used.push(n * unit_bytes);
                segments.push(Segment {
                    chunk: self.used.len() as u32 - 1,
                    offset: 0,
                    bytes: n * unit_bytes,
                    first_unit: first,
                    units: n,
                });
                first += n;
            }
        }
        self.placements.push(Placement {
            name: name.to_string(),
            unit_bytes,
            units,
            segments,
        });
        Ok(self.placements.len() - 1)
    }

    /// Bytes used per chunk.
    pub fn chunk_bytes(&self) -> &[u64] {
        &self.used
    }

    /// All placements in the order they were made.
    pub fn placements(&self) -> &[Placement] {
        &self.placements
    }

    /// Placement by index.
    pub fn placement(&self, index: usize) -> Result<&Placement> {
        self.placements
            .get(index)
            .ok_or_else(|| Error::Range(format!("arena: no placement {index}")))
    }

    /// Total bytes over all chunks.
    pub fn total_bytes(&self) -> u64 {
        self.used.iter().sum()
    }
}

/// How weights get into their arena chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UploadMode {
    /// The host writes straight into the target pages. The first read by the
    /// device then hits pages last written by the CPU.
    Direct,
    /// The host writes into a staging buffer; the device copies into the
    /// target, so the target pages are last written by the device.
    GpuCopy,
    /// Like `Direct`, followed by one read of the range by the device (which
    /// also yields a checksum that is compared with the host's).
    DirectThenTouch,
}

/// What an upload did.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct UploadStats {
    /// Bytes uploaded.
    pub bytes: u64,
    /// Submissions used by the device part.
    pub submissions: u32,
    /// Seconds spent in the device part.
    pub gpu_seconds: f64,
    /// Longest submission in seconds.
    pub longest_s: f64,
}

/// An allocated arena.
#[derive(Debug)]
pub struct Arena {
    plan: ArenaPlan,
    buffers: Vec<BufferId>,
    staging: Option<(BufferId, u64)>,
    scratch: Option<BufferId>,
    /// Bytes per copy submission in [`UploadMode::GpuCopy`].
    pub staging_bytes: u64,
    /// Assumed read rate (bytes per second) for planning the touch pass.
    pub touch_bytes_per_s: f64,
}

impl Arena {
    /// Allocates every chunk of the plan at once (early and in one go, so
    /// the pages come from memory that is still unfragmented).
    pub fn create(gpu: &mut Gpu, plan: ArenaPlan) -> Result<Arena> {
        let mut buffers = Vec::new();
        for bytes in plan.chunk_bytes() {
            match gpu.create_buffer_uninit(*bytes) {
                Ok(b) => buffers.push(b),
                Err(e) => {
                    for b in buffers {
                        gpu.destroy_buffer(b);
                    }
                    return Err(e);
                }
            }
        }
        Ok(Arena {
            plan,
            buffers,
            staging: None,
            scratch: None,
            staging_bytes: 4 << 20,
            touch_bytes_per_s: 20e9,
        })
    }

    /// The layout plan.
    pub fn plan(&self) -> &ArenaPlan {
        &self.plan
    }

    /// Buffer of a chunk.
    pub fn buffer(&self, chunk: u32) -> BufferId {
        self.buffers[chunk as usize]
    }

    /// Uploads the whole tensor `placement` from `data` (its logical bytes).
    pub fn upload(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        placement: usize,
        data: &[u8],
        mode: UploadMode,
    ) -> Result<UploadStats> {
        let bytes = self.plan.placement(placement)?.bytes();
        if data.len() as u64 != bytes {
            return Err(Error::Range(format!(
                "upload: {} bytes given, {bytes} expected",
                data.len()
            )));
        }
        self.upload_units(gpu, kernels, placement, 0, data, mode)
    }

    /// Uploads bytes into a buffer beside the arena, the way weights get into it.
    pub fn upload_buffer(
        &mut self,
        gpu: &mut Gpu,
        target: BufferId,
        data: &[u8],
        mode: UploadMode,
    ) -> Result<UploadStats> {
        let mut stats = UploadStats {
            bytes: data.len() as u64,
            ..UploadStats::default()
        };
        match mode {
            UploadMode::GpuCopy => self.copy_in(gpu, target, 0, data, &mut stats)?,
            UploadMode::Direct | UploadMode::DirectThenTouch => gpu.write_bytes(target, 0, data)?,
        }
        Ok(stats)
    }

    /// Through the staging buffer into `target` from `offset` on.
    fn copy_in(
        &mut self,
        gpu: &mut Gpu,
        target: BufferId,
        offset: u64,
        data: &[u8],
        stats: &mut UploadStats,
    ) -> Result<()> {
        let bytes = data.len() as u64;
        let piece = self
            .staging_bytes
            .max(4096)
            .min(gpu.caps().max_buffer_bytes());
        let staging = match self.staging {
            Some((b, size)) if size >= piece => b,
            _ => {
                if let Some((old, _)) = self.staging.take() {
                    gpu.destroy_buffer(old);
                }
                let b = gpu.create_buffer(piece)?;
                self.staging = Some((b, piece));
                b
            }
        };
        let mut done = 0u64;
        while done < bytes {
            let n = piece.min(bytes - done);
            gpu.write_bytes(staging, 0, &data[done as usize..(done + n) as usize])?;
            let pass = gpu.run_once(&[vec![Cmd::Copy {
                src: staging,
                src_offset: 0,
                dst: target,
                dst_offset: offset + done,
                bytes: n,
            }]])?;
            stats.submissions += pass.submissions;
            stats.gpu_seconds += pass.total_s;
            stats.longest_s = stats.longest_s.max(pass.longest_s);
            done += n;
        }
        Ok(())
    }

    /// Uploads whole units starting at `first_unit` (for tensors that are
    /// produced piece by piece). `data` must be a whole number of units.
    pub fn upload_units(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        placement: usize,
        first_unit: u64,
        data: &[u8],
        mode: UploadMode,
    ) -> Result<UploadStats> {
        let p = self.plan.placement(placement)?.clone();
        let units = data.len() as u64 / p.unit_bytes;
        if data.len() as u64 != units * p.unit_bytes || first_unit + units > p.units {
            return Err(Error::Range(format!(
                "upload of `{}`: {} bytes at unit {first_unit} do not fit {} units of {} bytes",
                p.name,
                data.len(),
                p.units,
                p.unit_bytes
            )));
        }
        let mut stats = UploadStats {
            bytes: data.len() as u64,
            ..UploadStats::default()
        };
        let last_unit = first_unit + units;
        for seg in &p.segments {
            let lo = seg.first_unit.max(first_unit);
            let hi = (seg.first_unit + seg.units).min(last_unit);
            if lo >= hi {
                continue;
            }
            let part = &data[((lo - first_unit) * p.unit_bytes) as usize
                ..((hi - first_unit) * p.unit_bytes) as usize];
            let seg_offset = seg.offset + (lo - seg.first_unit) * p.unit_bytes;
            let seg_bytes = (hi - lo) * p.unit_bytes;
            let target = self.buffer(seg.chunk);
            match mode {
                UploadMode::Direct => gpu.write_bytes(target, seg_offset, part)?,
                UploadMode::DirectThenTouch => {
                    gpu.write_bytes(target, seg_offset, part)?;
                    let sum =
                        self.touch(gpu, kernels, target, seg_offset, seg_bytes, &mut stats)?;
                    let want = host_checksum(part);
                    if sum != want {
                        return Err(Error::Check(format!(
                            "upload of `{}`: device checksum {sum:08x} differs from host {want:08x}",
                            p.name
                        )));
                    }
                }
                UploadMode::GpuCopy => {
                    self.copy_in(gpu, target, seg_offset, part, &mut stats)?;
                }
            }
        }
        Ok(stats)
    }

    /// Reads a byte range of a chunk once on the device and returns the XOR
    /// of its 32-bit words. Split into submissions by the time budget.
    pub fn touch(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        buffer: BufferId,
        offset: u64,
        bytes: u64,
        stats: &mut UploadStats,
    ) -> Result<u32> {
        const LS: u32 = 64;
        if !offset.is_multiple_of(4) || !bytes.is_multiple_of(4) {
            return Err(Error::Range("touch range must be word aligned".into()));
        }
        let key = KernelKey::Touch { local_size: LS };
        let pipeline = kernels.pipeline(gpu, &key)?;
        let scratch = match self.scratch {
            Some(b) => b,
            None => {
                let b = gpu.create_buffer(u64::from(LS) * 4)?;
                self.scratch = Some(b);
                b
            }
        };
        gpu.write_u32(scratch, 0, &[0u32; LS as usize])?;
        let first = (offset / 4) as u32;
        let words = (bytes / 4) as u32;
        let units = words.div_ceil(TOUCH_UNIT_WORDS);
        let unit_bytes = u64::from(TOUCH_UNIT_WORDS) * 4;
        let mut pc = [0u32; PC_WORDS];
        pc[1] = first;
        pc[2] = first + words;
        let stage = Stage::Work(Work {
            label: "touch".into(),
            pipeline,
            buffers: [buffer, scratch, scratch, scratch, scratch],
            pc,
            x_groups: 1,
            max_units: units,
            seconds_per_unit: unit_bytes as f64 / self.touch_bytes_per_s,
            weight_bytes_per_unit: 0,
            barrier_before: false,
            count_source: 0,
        });
        let program = Program::build(gpu, &[stage], 20e-6)?;
        let pass = program.run(gpu, &[units], 1, RunMode::Measured);
        program.free(gpu);
        let pass = pass?;
        stats.submissions += pass.submissions;
        stats.gpu_seconds += pass.total_s;
        stats.longest_s = stats.longest_s.max(pass.longest_s);
        Ok(gpu
            .read_u32(scratch, 0, LS as usize)?
            .into_iter()
            .fold(0, |a, b| a ^ b))
    }

    /// Reads a tensor back through the host mapping (tests and diagnostics).
    pub fn read_back(&self, gpu: &Gpu, placement: usize) -> Result<Vec<u8>> {
        let p = self.plan.placement(placement)?;
        let mut out = vec![0u8; p.bytes() as usize];
        for seg in &p.segments {
            let start = (seg.first_unit * p.unit_bytes) as usize;
            gpu.read_bytes(
                self.buffer(seg.chunk),
                seg.offset,
                &mut out[start..start + seg.bytes as usize],
            )?;
        }
        Ok(out)
    }

    /// Releases all buffers of the arena.
    pub fn free(self, gpu: &mut Gpu) {
        for b in self.buffers {
            gpu.destroy_buffer(b);
        }
        if let Some((b, _)) = self.staging {
            gpu.destroy_buffer(b);
        }
        if let Some(b) = self.scratch {
            gpu.destroy_buffer(b);
        }
    }
}

/// XOR of the little-endian 32-bit words of `bytes`.
pub fn host_checksum(bytes: &[u8]) -> u32 {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .fold(0, |a, c| a ^ u32::from_le_bytes(*c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_tensors_share_a_chunk_and_are_aligned() {
        let mut p = ArenaPlan::new(1 << 20, 4096).unwrap();
        let a = p.place("a", 10, 100).unwrap();
        let b = p.place("b", 3, 400).unwrap();
        assert_eq!(p.chunk_bytes().len(), 1);
        assert_eq!(p.placement(a).unwrap().segments[0].offset, 0);
        let sb = p.placement(b).unwrap().segments[0];
        assert_eq!(sb.offset, 4096);
        assert_eq!(sb.bytes, 1200);
    }

    #[test]
    fn a_large_tensor_crosses_chunks_between_whole_units() {
        // 10 units of 300 KiB into chunks of 1 MiB: 3 + 3 + 3 + 1.
        let unit = 300 << 10;
        let mut p = ArenaPlan::new(1 << 20, 4096).unwrap();
        let t = p.place("big", 10, unit).unwrap();
        let pl = p.placement(t).unwrap();
        let units: Vec<u64> = pl.segments.iter().map(|s| s.units).collect();
        assert_eq!(units, vec![3, 3, 3, 1]);
        let mut next = 0;
        for s in &pl.segments {
            assert_eq!(s.first_unit, next);
            assert_eq!(s.bytes, s.units * unit);
            assert!(s.offset + s.bytes <= 1 << 20);
            next += s.units;
        }
        assert_eq!(pl.segment_of(7).unwrap().0, 2);
        assert!(pl.segment_of(10).is_none());
        // A small tensor placed afterwards fills the tail of an existing chunk.
        let s = p.place("small", 1, 4096).unwrap();
        assert_eq!(p.chunk_bytes().len(), 4);
        assert_eq!(p.placement(s).unwrap().segments[0].chunk, 0);
    }

    #[test]
    fn real_block_stays_below_four_gib_per_buffer() {
        // 512 experts of 3 342 336 bytes: 1.71 GB. Four blocks need two chunks.
        let limit = crate::device::BUFFER_LIMIT;
        let mut p = ArenaPlan::new(limit, 2 << 20).unwrap();
        for i in 0..4 {
            p.place(&format!("block{i}"), 512, 3_342_336).unwrap();
        }
        assert_eq!(p.chunk_bytes().len(), 2);
        assert!(p.chunk_bytes().iter().all(|b| *b <= limit));
        // The head (262144 x 3072 in 8 bit with scales) alone is below the limit.
        let mut q = ArenaPlan::new(limit, 2 << 20).unwrap();
        q.place("head", 262_144, 3168).unwrap();
        assert_eq!(q.chunk_bytes().len(), 1);
        // A tensor above the limit is cut between units.
        let t = q.place("huge", 3_000_000, 3168).unwrap();
        assert!(q.placement(t).unwrap().segments.len() >= 3);
        assert!(q.chunk_bytes().iter().all(|b| *b <= limit));
    }

    #[test]
    fn impossible_requests_are_refused() {
        assert!(ArenaPlan::new(1 << 20, 10).is_err());
        assert!(ArenaPlan::new(1 << 33, 16).is_err());
        let mut p = ArenaPlan::new(1 << 20, 16).unwrap();
        assert!(p.place("odd", 1, 6).is_err());
        assert!(p.place("too-big-unit", 1, 2 << 20).is_err());
        assert!(p.place("none", 0, 4).is_err());
    }
}
