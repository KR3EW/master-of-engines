//! Running variant passes safely: kernels per measurement mode, dispatch
//! lists, the replay of buffer indices, the memory ledger and the timing
//! with growth and abort limits.

use crate::device::{BINDINGS, BufferId, Cmd, Gpu, GridSrc, PC_WORDS, PipelineId, RunMode};
use crate::error::{Error, Result};
use crate::kernels::Kernels;
use std::collections::HashMap;
use std::fmt::Write as _;

/// What a kernel does in a measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Mode {
    /// The real kernel.
    Full,
    /// Counter-probe: every workgroup starts and returns at once.
    LaunchOnly,
    /// Counter-probe: the same weight loads, folded into a word instead of
    /// being decoded and multiplied; nothing is stored.
    LoadOnly,
    /// Counter-probe: the same arithmetic on weight words computed from
    /// their index instead of loaded (block scales and activations are still
    /// read).
    ComputeOnly,
}

impl Mode {
    /// All modes, the real kernel first.
    pub const ALL: [Mode; 4] = [
        Mode::Full,
        Mode::LaunchOnly,
        Mode::LoadOnly,
        Mode::ComputeOnly,
    ];

    /// Value of the `MODE` define in the generated source.
    pub fn define(self) -> u32 {
        match self {
            Mode::Full => 0,
            Mode::LaunchOnly => 1,
            Mode::LoadOnly => 2,
            Mode::ComputeOnly => 3,
        }
    }

    /// Short name (also part of kernel identifiers).
    pub fn name(self) -> &'static str {
        match self {
            Mode::Full => "full",
            Mode::LaunchOnly => "launch-only",
            Mode::LoadOnly => "load-only",
            Mode::ComputeOnly => "compute-only",
        }
    }
}

/// A generated kernel: identifier (unique per source) and GLSL text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelSrc {
    /// Identifier, also the pipeline key.
    pub id: String,
    /// GLSL source.
    pub glsl: String,
}

/// Header of every variant kernel: version, identifier, local size, the
/// measurement mode, push constants and the (unused) control binding 0, and
/// `LOADW`, the weight-word load that the compute-only probe replaces by a
/// hash of the index.
pub(crate) fn head(id: &str, local_size: u32, mode: Mode, extensions: &[&str]) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "#version 450");
    for e in extensions {
        let _ = writeln!(s, "#extension {e} : require");
    }
    let _ = writeln!(s, "// generated kernel: {id}");
    let _ = writeln!(s, "#define LS {local_size}");
    let _ = writeln!(s, "#define MODE {}", mode.define());
    s.push_str(
        r#"#define PREC precise
layout(local_size_x = LS) in;
layout(push_constant) uniform Params { uint p[16]; } pc;
// Never-matching marker: the load-only probe stores only if its folded word
// equals it, so the loads stay alive and nothing is written.
#define SINK_MARK 0x9E3779B9u
uint hashw(uint i) {
    i ^= i >> 15u;
    i *= 0x2C1B3C6Du;
    i ^= i >> 12u;
    return i;
}
#if MODE == 3
#define LOADW(i) hashw(i)
#else
#define LOADW(i) W.w[i]
#endif
"#,
    );
    s
}

pub(crate) fn def(s: &mut String, name: &str, value: u32) {
    let _ = writeln!(s, "#define {name} {value}");
}

/// A dispatch of a variant pass.
#[derive(Debug, Clone, PartialEq)]
pub struct Dispatch {
    /// Index of the kernel in the variant's kernel list.
    pub kernel: usize,
    /// Buffers of bindings 0..6.
    pub buffers: [BufferId; BINDINGS],
    /// Push constants.
    pub pc: [u32; PC_WORDS],
    /// Workgroup counts.
    pub grid: [u32; 3],
}

/// One step of a pass.
#[derive(Debug, Clone, PartialEq)]
pub enum Step {
    /// Fill `words` words from word `word` of `buffer` with `value`.
    Fill {
        /// Target.
        buffer: BufferId,
        /// First word.
        word: u64,
        /// Word count.
        words: u64,
        /// Value.
        value: u32,
    },
    /// Earlier writes become visible.
    Barrier,
    /// A kernel.
    Dispatch(Dispatch),
}

/// A range of 32-bit words one binding of a dispatch reads or writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    /// Binding.
    pub binding: usize,
    /// First word.
    pub first: u64,
    /// One past the last word.
    pub end: u64,
    /// Whether the kernel writes the range.
    pub write: bool,
}

impl Span {
    /// A read range.
    pub fn read(binding: usize, first: u64, end: u64) -> Span {
        Span {
            binding,
            first,
            end,
            write: false,
        }
    }
    /// A write range.
    pub fn write(binding: usize, first: u64, end: u64) -> Span {
        Span {
            binding,
            first,
            end,
            write: true,
        }
    }
}

/// Checks replayed index ranges against the sizes of the bound buffers.
/// Returns the number of ranges checked.
pub fn check_spans(gpu: &Gpu, d: &Dispatch, spans: &[Span], label: &str) -> Result<usize> {
    check_spans_with(&|b| gpu.buffer_bytes(b).map(|x| x / 4), d, spans, label)
}

/// [`check_spans`] with the buffer sizes (in words) from `words_of`.
pub fn check_spans_with(
    words_of: &dyn Fn(BufferId) -> Result<u64>,
    d: &Dispatch,
    spans: &[Span],
    label: &str,
) -> Result<usize> {
    for s in spans {
        let b = *d.buffers.get(s.binding).ok_or_else(|| {
            Error::Range(format!("{label}: binding {} does not exist", s.binding))
        })?;
        let words = words_of(b)?;
        if s.first > s.end || s.end > words {
            return Err(Error::Range(format!(
                "{label}: binding {} {} words {}..{} outside the buffer of {words} words",
                s.binding,
                if s.write { "writes" } else { "reads" },
                s.first,
                s.end
            )));
        }
    }
    Ok(spans.len())
}

/// Bytes the search may hold on the device, and what it holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ledger {
    /// Upper limit of all buffers together.
    pub limit: u64,
    /// Upper limit of one buffer (exclusive).
    pub per_buffer: u64,
    /// Currently held.
    pub held: u64,
    /// Highest value of `held`.
    pub peak: u64,
}

impl Ledger {
    /// 8 GiB in total, every buffer below 4 GiB.
    pub const fn search() -> Ledger {
        Ledger {
            limit: 8 << 30,
            per_buffer: 4 << 30,
            held: 0,
            peak: 0,
        }
    }

    /// Allocates a buffer if the limits allow it.
    pub fn create(&mut self, gpu: &mut Gpu, bytes: u64, io: bool) -> Result<BufferId> {
        let size = bytes.max(16).next_multiple_of(16);
        if size >= self.per_buffer {
            return Err(Error::Range(format!(
                "buffer of {size} bytes: the search keeps every buffer below {} bytes",
                self.per_buffer
            )));
        }
        if self.held + size > self.limit {
            return Err(Error::Range(format!(
                "buffer of {size} bytes would raise the search's memory to {} bytes (limit {})",
                self.held + size,
                self.limit
            )));
        }
        let b = if io {
            gpu.create_io_buffer(size)?
        } else {
            gpu.create_buffer(size)?
        };
        self.held += size;
        self.peak = self.peak.max(self.held);
        Ok(b)
    }

    /// Releases a buffer.
    pub fn destroy(&mut self, gpu: &mut Gpu, b: BufferId) {
        if let Ok(size) = gpu.buffer_bytes(b) {
            self.held = self.held.saturating_sub(size);
        }
        gpu.destroy_buffer(b);
    }
}

/// Pipelines of generated variant kernels, built once per identifier.
#[derive(Debug, Default)]
pub struct Pipelines {
    ids: HashMap<String, PipelineId>,
}

impl Pipelines {
    /// The pipeline of `k`, translating and creating it on first use.
    pub fn get(
        &mut self,
        gpu: &mut Gpu,
        kernels: &mut Kernels,
        k: &KernelSrc,
    ) -> Result<PipelineId> {
        if let Some(p) = self.ids.get(&k.id) {
            return Ok(*p);
        }
        let spirv = kernels.compiler.spirv(&k.glsl)?;
        let p = gpu.pipeline(&k.id, &spirv)?;
        self.ids.insert(k.id.clone(), p);
        Ok(p)
    }
}

/// Turns the steps of several passes into one command list (one submission).
pub fn commands(passes: &[Vec<Step>], pipes: &[PipelineId]) -> Result<Vec<Cmd>> {
    let mut cmds = Vec::new();
    for steps in passes {
        for s in steps {
            match s {
                Step::Fill {
                    buffer,
                    word,
                    words,
                    value,
                } => cmds.push(Cmd::Fill {
                    buffer: *buffer,
                    offset: word * 4,
                    bytes: words * 4,
                    value: *value,
                }),
                Step::Barrier => cmds.push(Cmd::Barrier),
                Step::Dispatch(d) => {
                    let pipeline = *pipes.get(d.kernel).ok_or_else(|| {
                        Error::Range(format!("no pipeline for kernel {}", d.kernel))
                    })?;
                    cmds.push(Cmd::Dispatch {
                        pipeline,
                        buffers: d.buffers,
                        pc: d.pc,
                        grid: GridSrc::Fixed(d.grid),
                    });
                }
            }
        }
        // Passes of one submission share work buffers.
        cmds.push(Cmd::Barrier);
    }
    Ok(cmds)
}

/// Safety rules of a timing series.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limits {
    /// A submission is only sent if its predicted duration is below this.
    pub predicted_s: f64,
    /// Target duration of a timed submission (the pass count grows to it).
    pub target_s: f64,
    /// Largest pass count per submission.
    pub max_passes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            predicted_s: 0.1,
            target_s: 0.012,
            max_passes: 32,
        }
    }
}

/// Result of timing one series of passes.
#[derive(Debug, Clone, PartialEq)]
pub struct Timing {
    /// Passes per submission that the calibration settled on.
    pub passes: usize,
    /// Seconds per pass, one value per timed submission.
    pub per_pass_s: Vec<f64>,
    /// Longest submission of the series (calibration included).
    pub longest_s: f64,
}

impl Timing {
    /// Median seconds per pass.
    pub fn median(&self) -> f64 {
        median(&self.per_pass_s)
    }
    /// Smallest seconds per pass.
    pub fn best(&self) -> f64 {
        self.per_pass_s
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }
}

/// Median of a list (0 for an empty one).
pub fn median(v: &[f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
    }
}

/// Runs one submission of `n` passes (`make(i)` gives the steps of pass
/// `i`) and returns its duration.
pub fn submit(
    gpu: &mut Gpu,
    pipes: &[PipelineId],
    n: usize,
    make: &mut dyn FnMut(usize) -> Vec<Step>,
) -> Result<f64> {
    let passes: Vec<Vec<Step>> = (0..n).map(&mut *make).collect();
    let cmds = commands(&passes, pipes)?;
    let rec = gpu.record(&[cmds])?;
    let r = gpu.run(&rec, RunMode::Measured);
    gpu.free_recorded(rec);
    let stats = r?;
    Ok(stats.longest_s)
}

/// Finds the pass count per submission: starts with one pass and doubles
/// while a submission stays below the target, never sending a submission
/// whose predicted duration (twice the last one) reaches the limit.
pub fn calibrate(
    gpu: &mut Gpu,
    pipes: &[PipelineId],
    limits: Limits,
    make: &mut dyn FnMut(usize) -> Vec<Step>,
) -> Result<(usize, f64)> {
    let mut n = 1usize;
    let mut t = submit(gpu, pipes, n, make)?;
    let mut longest = t;
    while t < limits.target_s && n * 2 <= limits.max_passes && 2.0 * t < limits.predicted_s {
        n *= 2;
        t = submit(gpu, pipes, n, make)?;
        longest = longest.max(t);
    }
    Ok((n, longest))
}

/// Times `rounds` submissions of `n` passes.
pub fn time_series(
    gpu: &mut Gpu,
    pipes: &[PipelineId],
    n: usize,
    rounds: usize,
    make: &mut dyn FnMut(usize) -> Vec<Step>,
) -> Result<Timing> {
    let mut per = Vec::new();
    let mut longest = 0f64;
    for _ in 0..rounds {
        let t = submit(gpu, pipes, n, make)?;
        longest = longest.max(t);
        per.push(t / n as f64);
    }
    Ok(Timing {
        passes: n,
        per_pass_s: per,
        longest_s: longest,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_modes() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(median(&[]), 0.0);
        let names: Vec<&str> = Mode::ALL.iter().map(|m| m.name()).collect();
        assert_eq!(names.len(), 4);
        assert!(head("x", 64, Mode::ComputeOnly, &[]).contains("#define MODE 3"));
    }

    #[test]
    fn ledger_limits() {
        let l = Ledger::search();
        assert_eq!(l.limit, 8 << 30);
        assert_eq!(l.per_buffer, 4 << 30);
    }
}
