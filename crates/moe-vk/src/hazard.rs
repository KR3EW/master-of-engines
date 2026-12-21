//! A check of the recorded command lists for missing barriers.
//!
//! Commands of one queue that are not separated by a barrier may run at the
//! same time on many devices (and do on RADV), even when they sit in
//! different submissions: submission order alone makes no write visible.
//! Other drivers run consecutive dispatches one after the other, where a
//! missing barrier never shows. This check does not depend on the driver:
//! while a sequence is recorded it follows, per buffer, what the commands
//! since the last barrier wrote, and reports a command that reads it.
//!
//! What a dispatch reads and writes comes from its SPIR-V: a binding is
//! read when the shader loads through it (or uses it in an atomic), and
//! written when it stores through it. The ranges inside a buffer are not
//! known for dispatches (they follow from push constants and indices), so a
//! dispatch counts as touching the whole buffer of a binding; fills, copies
//! and the arguments of an indirect dispatch have their exact ranges. A
//! read after a write in the same buffer without a barrier in between is
//! therefore reported even when the two ranges happen not to overlap; such
//! a pair needs a barrier anyway or a reason it does not.
//!
//! Two dispatches of the same pipeline with the same buffers whose push
//! constants differ only in the control slot (word 0) and the unit offset
//! (word 15) are parts of one stage the planner cut along its units; they
//! are independent by construction and never reported against each other.
//!
//! Every recorded sequence counts from its start: a sequence is replayed
//! only after the previous one has finished (its fences were waited for).
//! Inside a sequence, submissions count as one stream (a batched replay
//! submits them back to back), unless the caller waits after each one
//! ([`Checker::submission_waited`]).

use std::collections::HashMap;

use crate::device::{BINDINGS, BufferId, Cmd, GridSrc, PC_WORDS, PipelineId};

/// How a shader uses one binding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Access {
    /// The shader loads through the binding.
    pub read: bool,
    /// The shader stores through the binding.
    pub write: bool,
}

/// Environment variable that switches the check on (`1`) or off (`0`), or
/// makes it print every finding to stderr instead of refusing the sequence
/// (`report`). Without it the check refuses in builds with debug assertions
/// (tests) only.
pub const CHECK_ENV: &str = "MOE_VK_CHECK_BARRIERS";

/// Whether findings are only printed ([`CHECK_ENV`] is `report`).
pub fn report_only() -> bool {
    std::env::var(CHECK_ENV).is_ok_and(|v| v.trim() == "report")
}

/// Whether recorded sequences are checked: by [`CHECK_ENV`], else in builds
/// with debug assertions.
pub fn enabled() -> bool {
    match std::env::var(CHECK_ENV) {
        Ok(v) => v.trim() != "0",
        Err(_) => cfg!(debug_assertions),
    }
}

const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_COPY_MEMORY: u32 = 63;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_PTR_ACCESS_CHAIN: u32 = 67;
const OP_IN_BOUNDS_PTR_ACCESS_CHAIN: u32 = 70;
const OP_DECORATE: u32 = 71;
const OP_COPY_OBJECT: u32 = 83;
const OP_FUNCTION_CALL: u32 = 57;
const OP_ATOMIC_LOAD: u32 = 227;
const OP_ATOMIC_STORE: u32 = 228;
const OP_ATOMIC_FIRST_RMW: u32 = 229; // OpAtomicExchange
const OP_ATOMIC_LAST_RMW: u32 = 242; // OpAtomicXor
const OP_ATOMIC_FADD: u32 = 6035;
const OP_ATOMIC_FMIN: u32 = 5614;
const OP_ATOMIC_FMAX: u32 = 5615;
const DECORATION_BINDING: u32 = 33;
const DECORATION_SET: u32 = 34;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_BUFFER: u32 = 12;

/// The use of every binding of descriptor set 0 by a compute shader.
///
/// A module that cannot be read counts as reading and writing every binding
/// (the check then reports more, never less).
pub fn spirv_access(spirv: &[u32]) -> [Access; BINDINGS] {
    let all = [Access {
        read: true,
        write: true,
    }; BINDINGS];
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return all;
    }
    let mut binding: HashMap<u32, u32> = HashMap::new();
    let mut set: HashMap<u32, u32> = HashMap::new();
    // Pointer id -> the buffer variable it points into.
    let mut root: HashMap<u32, u32> = HashMap::new();
    let mut acc: HashMap<u32, Access> = HashMap::new();
    let mut i = 5;
    while i < spirv.len() {
        let word = spirv[i];
        let count = (word >> 16) as usize;
        let op = word & 0xFFFF;
        if count == 0 || i + count > spirv.len() {
            return all;
        }
        let a = &spirv[i + 1..i + count];
        let mut touch = |ptr: u32, read: bool, write: bool| {
            if let Some(v) = root.get(&ptr) {
                let e = acc.entry(*v).or_default();
                e.read |= read;
                e.write |= write;
            }
        };
        match op {
            OP_DECORATE if a.len() >= 3 && a[1] == DECORATION_BINDING => {
                binding.insert(a[0], a[2]);
            }
            OP_DECORATE if a.len() >= 3 && a[1] == DECORATION_SET => {
                set.insert(a[0], a[2]);
            }
            OP_VARIABLE if a.len() >= 3 && matches!(a[2], STORAGE_BUFFER | STORAGE_UNIFORM) => {
                root.insert(a[1], a[1]);
            }
            OP_ACCESS_CHAIN
            | OP_IN_BOUNDS_ACCESS_CHAIN
            | OP_PTR_ACCESS_CHAIN
            | OP_IN_BOUNDS_PTR_ACCESS_CHAIN
            | OP_COPY_OBJECT
                if a.len() >= 3 =>
            {
                if let Some(v) = root.get(&a[2]).copied() {
                    root.insert(a[1], v);
                }
            }
            OP_LOAD if a.len() >= 3 => touch(a[2], true, false),
            OP_ATOMIC_LOAD if a.len() >= 3 => touch(a[2], true, false),
            OP_STORE if !a.is_empty() => touch(a[0], false, true),
            OP_ATOMIC_STORE if !a.is_empty() => touch(a[0], false, true),
            OP_COPY_MEMORY if a.len() >= 2 => {
                touch(a[0], false, true);
                touch(a[1], true, false);
            }
            OP_ATOMIC_FIRST_RMW..=OP_ATOMIC_LAST_RMW
            | OP_ATOMIC_FADD
            | OP_ATOMIC_FMIN
            | OP_ATOMIC_FMAX
                if a.len() >= 3 =>
            {
                touch(a[2], true, true)
            }
            // A pointer handed to a function: anything may happen to it.
            OP_FUNCTION_CALL if a.len() >= 3 => {
                for p in &a[3..] {
                    touch(*p, true, true);
                }
            }
            _ => {}
        }
        i += count;
    }
    let mut out = [Access::default(); BINDINGS];
    for (var, b) in binding {
        if set.get(&var).copied().unwrap_or(0) != 0 || !root.contains_key(&var) {
            continue;
        }
        if let (Some(slot), Some(a)) = (out.get_mut(b as usize), acc.get(&var)) {
            slot.read |= a.read;
            slot.write |= a.write;
        }
    }
    out
}

/// A range of a buffer touched since the last barrier, with the command
/// that touched it.
#[derive(Debug, Clone)]
struct Touch {
    buffer: BufferId,
    lo: u64,
    hi: u64,
    by: String,
    part: Option<Part>,
}

/// What makes two dispatches parts of one stage.
type Part = (PipelineId, [BufferId; BINDINGS], [u32; PC_WORDS]);

fn part_of(cmd: &Cmd) -> Option<Part> {
    match cmd {
        Cmd::Dispatch {
            pipeline,
            buffers,
            pc,
            ..
        } => {
            let mut p = *pc;
            p[0] = 0;
            p[PC_WORDS - 1] = 0;
            Some((*pipeline, *buffers, p))
        }
        _ => None,
    }
}

/// The follower of one recorded sequence.
#[derive(Debug, Default)]
pub struct Checker {
    written: Vec<Touch>,
    read: Vec<Touch>,
    /// Hazards found: a read of what an earlier command wrote, with no
    /// barrier in between.
    pub found: Vec<String>,
    /// Writes into what an earlier command read or wrote, with no barrier in
    /// between (reported, not refused: at whole-buffer granularity two
    /// dispatches into different ranges of one buffer look the same).
    pub overwrites: Vec<String>,
}

fn overlaps(t: &Touch, buffer: BufferId, lo: u64, hi: u64, part: &Option<Part>) -> bool {
    t.buffer == buffer && lo < t.hi && t.lo < hi && (part.is_none() || t.part != *part)
}

impl Checker {
    /// Marks the end of a submission the caller waits for before it submits
    /// the next one: everything before it is complete.
    pub fn submission_waited(&mut self) {
        self.written.clear();
        self.read.clear();
    }

    /// Follows one command of submission `sub`, command `idx`; `access`
    /// gives the bindings of a pipeline, `name` its name for reports.
    pub fn command(
        &mut self,
        sub: usize,
        idx: usize,
        cmd: &Cmd,
        access: &dyn Fn(PipelineId) -> [Access; BINDINGS],
        name: &dyn Fn(PipelineId) -> String,
    ) {
        let part = part_of(cmd);
        let mut reads: Vec<(BufferId, u64, u64)> = Vec::new();
        let mut writes: Vec<(BufferId, u64, u64)> = Vec::new();
        let what = match cmd {
            Cmd::Barrier => {
                self.written.clear();
                self.read.clear();
                return;
            }
            // Timestamps touch no buffer (their pool is reset at the start).
            Cmd::ResetTimestamps { .. } | Cmd::Timestamp { .. } => return,
            Cmd::Dispatch {
                pipeline,
                buffers,
                grid,
                ..
            } => {
                let acc = access(*pipeline);
                for (b, a) in buffers.iter().zip(acc) {
                    if a.read {
                        reads.push((*b, 0, u64::MAX));
                    }
                    if a.write {
                        writes.push((*b, 0, u64::MAX));
                    }
                }
                if let GridSrc::Indirect { buffer, offset } = grid {
                    reads.push((*buffer, *offset, offset + 12));
                }
                format!("dispatch `{}`", name(*pipeline))
            }
            Cmd::Fill {
                buffer,
                offset,
                bytes,
                ..
            } => {
                writes.push((*buffer, *offset, offset + bytes));
                format!("fill of buffer {} [{offset}+{bytes}]", buffer.0)
            }
            Cmd::Copy {
                src,
                src_offset,
                dst,
                dst_offset,
                bytes,
            } => {
                reads.push((*src, *src_offset, src_offset + bytes));
                writes.push((*dst, *dst_offset, dst_offset + bytes));
                format!(
                    "copy of buffer {} [{src_offset}+{bytes}] to buffer {} [{dst_offset}]",
                    src.0, dst.0
                )
            }
        };
        for (b, lo, hi) in &reads {
            if let Some(t) = self
                .written
                .iter()
                .find(|t| overlaps(t, *b, *lo, *hi, &part))
            {
                self.found.push(format!(
                    "submission {sub}, command {idx}: {what} reads buffer {} written by {} without a barrier in between",
                    b.0, t.by
                ));
            }
        }
        for (b, lo, hi) in &writes {
            let earlier = self
                .read
                .iter()
                .map(|t| (t, "read"))
                .chain(self.written.iter().map(|t| (t, "written")))
                .find(|(t, _)| overlaps(t, *b, *lo, *hi, &part));
            if let Some((t, how)) = earlier {
                self.overwrites.push(format!(
                    "submission {sub}, command {idx}: {what} writes buffer {} {how} by {} without a barrier in between",
                    b.0, t.by
                ));
            }
        }
        for (b, lo, hi) in reads {
            self.read.push(Touch {
                buffer: b,
                lo,
                hi,
                by: format!("{what} (submission {sub}, command {idx})"),
                part,
            });
        }
        for (b, lo, hi) in writes {
            self.written.push(Touch {
                buffer: b,
                lo,
                hi,
                by: format!("{what} (submission {sub}, command {idx})"),
                part,
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::PC_WORDS;

    /// A module by hand: binding 1 loaded, binding 2 stored, binding 3
    /// declared and unused.
    fn module() -> Vec<u32> {
        let mut w = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
        let mut ins = |op: u32, args: &[u32]| {
            w.push(((args.len() as u32 + 1) << 16) | op);
            w.extend_from_slice(args);
        };
        ins(OP_DECORATE, &[10, DECORATION_SET, 0]);
        ins(OP_DECORATE, &[10, DECORATION_BINDING, 1]);
        ins(OP_DECORATE, &[11, DECORATION_SET, 0]);
        ins(OP_DECORATE, &[11, DECORATION_BINDING, 2]);
        ins(OP_DECORATE, &[12, DECORATION_SET, 0]);
        ins(OP_DECORATE, &[12, DECORATION_BINDING, 3]);
        ins(OP_VARIABLE, &[1, 10, STORAGE_BUFFER]);
        ins(OP_VARIABLE, &[1, 11, STORAGE_BUFFER]);
        ins(OP_VARIABLE, &[1, 12, STORAGE_BUFFER]);
        ins(OP_ACCESS_CHAIN, &[2, 20, 10, 5]);
        ins(OP_LOAD, &[3, 21, 20]);
        ins(OP_ACCESS_CHAIN, &[2, 22, 11, 5]);
        ins(OP_STORE, &[22, 21]);
        w
    }

    #[test]
    fn bindings_are_read_from_loads_and_stores() {
        let a = spirv_access(&module());
        assert_eq!(
            a[1],
            Access {
                read: true,
                write: false
            }
        );
        assert_eq!(
            a[2],
            Access {
                read: false,
                write: true
            }
        );
        assert_eq!(a[3], Access::default());
        assert_eq!(a[0], Access::default());
        // Not SPIR-V: everything counts.
        assert!(spirv_access(&[1, 2, 3]).iter().all(|a| a.read && a.write));
    }

    #[test]
    fn bindings_of_a_compiled_shader() {
        let mut c = crate::compile::Compiler::new(None);
        if !c.glslc_available() {
            eprintln!("SKIP bindings_of_a_compiled_shader: no `glslc`");
            return;
        }
        let src = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 1) readonly buffer A { float a[]; };
layout(std430, set = 0, binding = 2) buffer B { float b[]; };
layout(std430, set = 0, binding = 3) buffer C { uint c[]; };
layout(std430, set = 0, binding = 4) buffer D { float d[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    b[i] = a[i] * 2.0;
    atomicAdd(c[0], 1u);
}
"#;
        let a = spirv_access(&c.spirv(src).expect("compile"));
        assert_eq!(
            a[1],
            Access {
                read: true,
                write: false
            }
        );
        assert_eq!(
            a[2],
            Access {
                read: false,
                write: true
            }
        );
        assert_eq!(
            a[3],
            Access {
                read: true,
                write: true
            }
        );
        assert_eq!(a[4], Access::default());
    }

    #[test]
    fn the_device_refuses_a_read_after_a_write_without_a_barrier() {
        if !enabled() || report_only() {
            eprintln!("SKIP: {CHECK_ENV} switches the check off");
            return;
        }
        let mut c = crate::compile::Compiler::new(None);
        let mut gpu = match crate::device::Gpu::new(crate::device::DeviceConfig::for_test(1 << 20))
        {
            Ok(g) => g,
            Err(e) => {
                eprintln!("SKIP: no usable Vulkan device ({e})");
                return;
            }
        };
        if !c.glslc_available() {
            eprintln!("SKIP: no `glslc`");
            return;
        }
        let src = r#"#version 450
layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 1) readonly buffer A { float a[]; };
layout(std430, set = 0, binding = 2) writeonly buffer B { float b[]; };
void main() { uint i = gl_GlobalInvocationID.x; b[i] = a[i] + 1.0; }
"#;
        let p = gpu
            .pipeline("hazard-test", &c.spirv(src).expect("compile"))
            .expect("pipeline");
        let bufs: Vec<BufferId> = (0..3)
            .map(|_| gpu.create_buffer(256).expect("buffer"))
            .collect();
        let step = |from: BufferId, to: BufferId| {
            let mut b = [from; BINDINGS];
            b[1] = from;
            b[2] = to;
            Cmd::Dispatch {
                pipeline: p,
                buffers: b,
                pc: [0; PC_WORDS],
                grid: GridSrc::Fixed([1, 1, 1]),
            }
        };
        // x -> y, then y -> z: the second reads what the first wrote.
        let (x, y, z) = (bufs[0], bufs[1], bufs[2]);
        let e = gpu.record(&[vec![step(x, y), step(y, z)]]).unwrap_err();
        assert!(e.to_string().contains("missing barrier"), "{e}");
        // In two submissions of one sequence (a batched replay): refused too.
        assert!(gpu.record(&[vec![step(x, y)], vec![step(y, z)]]).is_err());
        // With a barrier, and when every submission is waited for: accepted.
        let rec = gpu
            .record(&[vec![step(x, y), Cmd::Barrier, step(y, z)]])
            .expect("with a barrier");
        gpu.free_recorded(rec);
        gpu.run_once(&[vec![step(x, y)], vec![step(y, z)]])
            .expect("waited submissions");
        for b in bufs {
            gpu.destroy_buffer(b);
        }
    }

    fn dispatch(p: u32, bufs: [u32; BINDINGS]) -> Cmd {
        Cmd::Dispatch {
            pipeline: PipelineId(p),
            buffers: bufs.map(BufferId),
            pc: [0; PC_WORDS],
            grid: GridSrc::Fixed([1, 1, 1]),
        }
    }

    #[test]
    fn a_read_after_a_write_needs_a_barrier() {
        let acc = |_: PipelineId| spirv_access(&module());
        let name = |p: PipelineId| format!("k{}", p.0);
        let mut b = [0u32; BINDINGS];
        b[1] = 7; // read
        b[2] = 8; // written
        let mut c = [0u32; BINDINGS];
        c[1] = 8; // reads what the first wrote
        c[2] = 9;
        // Without a barrier: reported, also across submissions.
        let mut k = Checker::default();
        k.command(0, 0, &dispatch(1, b), &acc, &name);
        k.command(1, 0, &dispatch(2, c), &acc, &name);
        assert_eq!(k.found.len(), 1, "{:?}", k.found);
        assert!(k.found[0].contains("`k2` reads buffer 8 written by dispatch `k1`"));
        // With a barrier: nothing.
        let mut k = Checker::default();
        k.command(0, 0, &dispatch(1, b), &acc, &name);
        k.command(0, 1, &Cmd::Barrier, &acc, &name);
        k.command(0, 2, &dispatch(2, c), &acc, &name);
        assert!(k.found.is_empty());
        // Fills and copies count with their ranges.
        let mut k = Checker::default();
        let fill = Cmd::Fill {
            buffer: BufferId(8),
            offset: 0,
            bytes: 16,
            value: 0,
        };
        let copy = |o: u64| Cmd::Copy {
            src: BufferId(8),
            src_offset: o,
            dst: BufferId(9),
            dst_offset: 0,
            bytes: 16,
        };
        k.command(0, 0, &fill, &acc, &name);
        k.command(0, 1, &copy(16), &acc, &name);
        assert!(k.found.is_empty());
        k.command(0, 2, &copy(8), &acc, &name);
        assert_eq!(k.found.len(), 1);
    }

    #[test]
    fn parts_of_one_stage_and_waited_submissions_are_not_reported() {
        let acc = |_: PipelineId| {
            let mut a = [Access::default(); BINDINGS];
            a[1] = Access {
                read: true,
                write: true,
            };
            a
        };
        let name = |p: PipelineId| format!("k{}", p.0);
        let mut bufs = [0u32; BINDINGS];
        bufs[1] = 8;
        let part = |slot: u32, unit: u32, other: u32| {
            let mut pc = [0u32; PC_WORDS];
            pc[0] = slot;
            pc[PC_WORDS - 1] = unit;
            pc[3] = other;
            Cmd::Dispatch {
                pipeline: PipelineId(1),
                buffers: bufs.map(BufferId),
                pc,
                grid: GridSrc::Fixed([1, 1, 1]),
            }
        };
        let mut k = Checker::default();
        k.command(0, 0, &part(0, 0, 5), &acc, &name);
        k.command(0, 1, &part(1, 40, 5), &acc, &name);
        assert!(k.found.is_empty() && k.overwrites.is_empty());
        // Another push constant: another stage, reported.
        k.command(0, 2, &part(2, 0, 6), &acc, &name);
        assert_eq!(k.found.len(), 1);
        // A wait after a submission completes everything before it.
        let mut k = Checker::default();
        k.command(0, 0, &part(0, 0, 5), &acc, &name);
        k.submission_waited();
        k.command(1, 0, &part(0, 0, 6), &acc, &name);
        assert!(k.found.is_empty());
    }
}
