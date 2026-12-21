//! Load-pattern probes: the same bytes read with different access patterns
//! and different numbers of waves, nothing computed. They separate "how the
//! kernel reads" from "what it computes".
//!
//! Every workgroup (64 lanes, one wave) reads `p2` words from word
//! `p1 + wg * p2` of binding 1 and folds them into one word, which is only
//! stored if it equals a marker it never equals (binding 2, limit `p3`).

use crate::device::{BufferId, Gpu, PC_WORDS};
use crate::error::{Error, Result};
use crate::variant::rig::{Dispatch, KernelSrc, Mode, Span, Step, check_spans, def, head};

/// An access pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Pattern {
    /// Consecutive lanes on consecutive words, `inflight` loads per lane
    /// issued before any is used.
    Coal32 {
        /// Loads per lane in flight.
        inflight: u32,
    },
    /// Consecutive lanes on consecutive 16-byte pieces (1 KiB per wave and
    /// load).
    Coal128 {
        /// Loads per lane in flight.
        inflight: u32,
    },
    /// Every lane reads 32 contiguous bytes (two 16-byte loads), 2 KiB per
    /// wave and pair.
    Pair256 {
        /// Pairs per lane in flight.
        inflight: u32,
    },
    /// Every lane reads its own contiguous run of `run` words (16-byte
    /// loads), lanes `run` words apart: the access of one lane per matrix
    /// row of the standard up kernel (run 96 = the codes of a row).
    LaneRun {
        /// Words per lane.
        run: u32,
        /// Loads per lane in flight.
        inflight: u32,
    },
}

impl Pattern {
    /// Words one workgroup reads per step.
    pub fn step_words(&self) -> u32 {
        match *self {
            Pattern::Coal32 { inflight } => 64 * inflight,
            Pattern::Coal128 { inflight } => 256 * inflight,
            Pattern::Pair256 { inflight } => 512 * inflight,
            Pattern::LaneRun { run, .. } => 64 * run,
        }
    }

    /// Short name.
    pub fn name(&self) -> String {
        match *self {
            Pattern::Coal32 { inflight } => format!("coal32-f{inflight}"),
            Pattern::Coal128 { inflight } => format!("coal128-f{inflight}"),
            Pattern::Pair256 { inflight } => format!("pair256-f{inflight}"),
            Pattern::LaneRun { run, inflight } => format!("lanerun{run}-f{inflight}"),
        }
    }

    /// Checks the parameters.
    pub fn check(&self) -> Result<()> {
        let ok = match *self {
            Pattern::Coal32 { inflight }
            | Pattern::Coal128 { inflight }
            | Pattern::Pair256 { inflight } => (1..=16).contains(&inflight),
            Pattern::LaneRun { run, inflight } => {
                run.is_multiple_of(4 * inflight) && (1..=8).contains(&inflight) && run <= 1024
            }
        };
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!(
                "pattern {} not supported",
                self.name()
            )))
        }
    }
}

/// The probe kernel of a pattern.
pub fn pattern_glsl(p: Pattern) -> Result<KernelSrc> {
    p.check()?;
    let id = format!("variant2/pattern/{}", p.name());
    let mut s = head(&id, 64, Mode::Full, &[]);
    let (kind, f, run) = match p {
        Pattern::Coal32 { inflight } => (0, inflight, 0),
        Pattern::Coal128 { inflight } => (1, inflight, 0),
        Pattern::Pair256 { inflight } => (2, inflight, 0),
        Pattern::LaneRun { run, inflight } => (3, inflight, run),
    };
    def(&mut s, "KIND", kind);
    def(&mut s, "F", f);
    def(&mut s, "RUN", run);
    def(&mut s, "STEP", p.step_words());
    s.push_str(
        r#"
layout(std430, set = 0, binding = 1) readonly buffer B1 { uint w[]; } W;
layout(std430, set = 0, binding = 1) readonly buffer B1v4 { uvec4 w[]; } W4;
layout(std430, set = 0, binding = 2) writeonly buffer B2 { uint o[]; } O;

void main() {
    uint lane = gl_LocalInvocationID.x;
    uint first = pc.p[1] + gl_WorkGroupID.x * pc.p[2];
    uint end = first + pc.p[2];
    uint x = 0u;
    for (uint b = first; b + STEP <= end; b += STEP) {
#if KIND == 0
        uint v[F];
        for (uint u = 0u; u < F; u++) v[u] = W.w[b + u * 64u + lane];
        for (uint u = 0u; u < F; u++) x ^= v[u];
#elif KIND == 1
        uvec4 v[F];
        for (uint u = 0u; u < F; u++) v[u] = W4.w[(b >> 2u) + u * 64u + lane];
        for (uint u = 0u; u < F; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
#elif KIND == 2
        uvec4 v[2u * F];
        for (uint u = 0u; u < F; u++) {
            v[2u * u] = W4.w[(b >> 2u) + (u * 64u + lane) * 2u];
            v[2u * u + 1u] = W4.w[(b >> 2u) + (u * 64u + lane) * 2u + 1u];
        }
        for (uint u = 0u; u < 2u * F; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
#else
        uint rb = (b + lane * RUN) >> 2u;
        for (uint q = 0u; q < RUN / 4u; q += F) {
            uvec4 v[F];
            for (uint u = 0u; u < F; u++) v[u] = W4.w[rb + q + u];
            for (uint u = 0u; u < F; u++) x ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
        }
#endif
    }
    uint ob = gl_WorkGroupID.x * 64u + lane;
    if (x == SINK_MARK && ob < pc.p[3]) O.o[ob] = x;
}
"#,
    );
    Ok(KernelSrc { id, glsl: s })
}

/// Steps reading `words` words from word `first` of `buf` with `groups`
/// workgroups; `words` is rounded down to whole steps per workgroup.
/// Returns the steps and the words actually read.
pub fn pattern_steps(
    gpu: &Gpu,
    p: Pattern,
    buf: BufferId,
    out: BufferId,
    first: u64,
    words: u64,
    groups: u32,
) -> Result<(Vec<Step>, u64)> {
    let step = u64::from(p.step_words());
    let per = words / u64::from(groups.max(1)) / step * step;
    if per == 0 {
        return Err(Error::Plan(
            "pattern probe: less than one step per workgroup".into(),
        ));
    }
    let total = per * u64::from(groups);
    let as32 = |v: u64| {
        u32::try_from(v).map_err(|_| Error::Range("pattern probe beyond 2^32 words".into()))
    };
    let mut pc = [0u32; PC_WORDS];
    pc[1] = as32(first)?;
    pc[2] = as32(per)?;
    pc[3] = as32(gpu.buffer_bytes(out)? / 4)?;
    let d = Dispatch {
        kernel: 0,
        buffers: [out, buf, out, out, out, out],
        pc,
        grid: [groups, 1, 1],
    };
    let spans = [
        Span::read(1, first, first + total),
        Span::write(2, 0, (u64::from(groups) * 64).min(u64::from(pc[3]))),
    ];
    if !first.is_multiple_of(4) {
        return Err(Error::Range(
            "pattern probe: first word must be a multiple of 4".into(),
        ));
    }
    check_spans(gpu, &d, &spans, "pattern probe")?;
    Ok((vec![Step::Dispatch(d)], total))
}

/// The patterns of the search: same bytes, different access.
pub fn catalogue() -> Vec<Pattern> {
    vec![
        Pattern::Coal32 { inflight: 1 },
        Pattern::Coal32 { inflight: 4 },
        Pattern::Coal128 { inflight: 1 },
        Pattern::Coal128 { inflight: 4 },
        Pattern::Coal128 { inflight: 8 },
        Pattern::Pair256 { inflight: 2 },
        Pattern::Pair256 { inflight: 4 },
        Pattern::LaneRun {
            run: 96,
            inflight: 1,
        },
        Pattern::LaneRun {
            run: 96,
            inflight: 4,
        },
        Pattern::LaneRun {
            run: 16,
            inflight: 4,
        },
    ]
}

/// Workgroup counts of the wave series.
pub const WAVES: [u32; 8] = [1, 4, 16, 40, 160, 640, 2560, 10240];
