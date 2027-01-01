#[path = "pacing.rs"]
pub mod pacing;
use crate::device::Cmd;
use std::{
    fs::File,
    io::Write,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicBool, AtomicU8, Ordering},
    },
};
struct Trace {
    file: Option<File>,
    row: Vec<u8>,
    epoch: Option<std::time::Instant>,
    n: u64,
    /// Submissions outside requests, the slow ones among them and the longest: what an
    /// admission is judged by.
    tried: u64,
    slow: u64,
    max: u64,
    uploads: u64,
    bytes: u64,
}
static TRACE: OnceLock<Mutex<Trace>> = OnceLock::new();
static PHASE: AtomicU8 = AtomicU8::new(0);
static PROMPT: AtomicBool = AtomicBool::new(false);
const NAMES: [&str; 5] = ["upload", "single1", "single2", "bundled", "request"];
/// Activate before opening a single server device. A driver error terminates the process.
pub fn start(path: &std::path::Path) -> Result<(), String> {
    start_with(path, false)
}
/// Start a fresh trace, using the requested timing writer.
pub fn start_with(path: &std::path::Path, direct: bool) -> Result<(), String> {
    start_guarded(Some(path), direct)
}
/// Enable deadlines, fence checks, the device guard and admission counters.
/// The optional destination affects only row formatting and file I/O.
pub fn start_guarded(path: Option<&std::path::Path>, direct: bool) -> Result<(), String> {
    let file = path
        .map(File::create_new)
        .transpose()
        .map_err(|e| e.to_string())?;
    pacing::set(if direct {
        pacing::Mode::Direct
    } else {
        pacing::Mode::Stock
    });
    TRACE
        .set(Mutex::new(Trace {
            file,
            row: Vec::with_capacity(256),
            epoch: Some(std::time::Instant::now()),
            n: 0,
            tried: 0,
            slow: 0,
            max: 0,
            uploads: 0,
            bytes: 0,
        }))
        .map_err(|_| "duplicate trace".into())
}
/// Marks submissions as prompt processing until it is dropped.
pub(crate) struct Prompt(());
impl Prompt {
    pub(crate) fn enter() -> Self {
        PROMPT.store(true, Ordering::SeqCst);
        Self(())
    }
}
impl Drop for Prompt {
    fn drop(&mut self) {
        PROMPT.store(false, Ordering::SeqCst);
    }
}
fn path() -> &'static str {
    if PROMPT.load(Ordering::SeqCst) {
        "prompt"
    } else {
        "write"
    }
}
/// Whether strict submission auditing was requested.
pub fn enabled() -> bool {
    active()
}
pub(crate) fn complete() {
    if let Some(lock) = TRACE.get() {
        let t = lock.lock().unwrap_or_else(|_| stop("trace lock"));
        eprintln!("{{\"event\":\"device_closed\",\"n\":{}}}", t.n);
    }
}
pub(crate) fn active() -> bool {
    TRACE.get().is_some()
}
pub(crate) fn half() -> bool {
    PHASE.load(Ordering::SeqCst) == 3
}
pub(crate) fn phase() -> u8 {
    PHASE.load(Ordering::SeqCst)
}
/// Only after both isolated replay passes and before requests.
pub fn in_bundled_warmup() -> bool {
    PHASE.load(Ordering::SeqCst) == 3
}
/// The whole warm-up, its rounds of single kernels included.
pub(crate) fn in_warmup() -> bool {
    matches!(phase(), 1..=3)
}
pub(crate) fn single() -> bool {
    matches!(PHASE.load(Ordering::SeqCst), 1 | 2)
}
pub(crate) fn stop(e: impl std::fmt::Display) -> ! {
    let _ = writeln!(std::io::stderr(), "safety stop: {e}");
    leave(3)
}
/// Ends the process at once. What the driver would clean up at an orderly exit is in use: other
/// threads may still translate kernels, and the exit could crash or hang and lose the code.
/// Nothing else is lost: the log and the trace are written without a buffer, files of
/// conversations have their names only once they are whole, and the system gives locks back.
pub(crate) fn leave(code: i32) -> ! {
    #[cfg(unix)]
    // SAFETY: takes a number and does not return.
    unsafe {
        libc::_exit(code)
    }
    #[cfg(not(unix))]
    std::process::exit(code)
}
/// Move forward exactly one phase. Require the distribution before serving.
pub fn advance() {
    let Some(lock) = TRACE.get() else { return };
    let t = lock.lock().unwrap_or_else(|_| stop("trace lock"));
    let old = PHASE.fetch_add(1, Ordering::SeqCst);
    // Nothing runs with the driver that computes nothing, so there are no times to judge.
    let timed = !crate::null_driver::enabled();
    if old >= 4 || (old >= 2 && timed && (t.uploads == 0 || !ready(t.tried, t.slow, t.max))) {
        stop("first use rejected")
    }
    if old == 3 {
        eprintln!(
            "{{\"event\":\"admitted\",\"n\":{},\"max_ns\":{},\"slow\":{},\"uploads\":{},\"upload_bytes\":{}}}",
            t.n, t.max, t.slow, t.uploads, t.bytes
        );
    }
}
/// Between requests: the submissions that follow belong to round 1, 2 or 3 of a further proof
/// (alone, alone, bundled). Only one thread submits, so no request can run meanwhile.
pub fn enter_round(round: u8) {
    if !active() {
        return;
    }
    if !(1..=3).contains(&round) || phase() != 4 {
        stop("round of a further proof outside serving")
    }
    if round == 3 {
        judge()
    }
    PHASE.store(round, Ordering::SeqCst);
}
/// Ends a round of [`enter_round`]: requests may follow.
pub fn leave_round() {
    if !active() {
        return;
    }
    if !matches!(phase(), 1..=3) {
        stop("no round of a further proof")
    }
    judge();
    PHASE.store(4, Ordering::SeqCst);
}
fn judge() {
    let Some(lock) = TRACE.get() else { return };
    let t = lock.lock().unwrap_or_else(|_| stop("trace lock"));
    if !ready(t.tried, t.slow, t.max) {
        stop("first use rejected")
    }
}
pub(crate) fn note(
    start: std::time::Instant,
    ns: u128,
    limit: u64,
    (kind, bytes, pipe): (&str, u64, i64),
    ok: bool,
) {
    let mut t = TRACE
        .get()
        .expect("audit active")
        .lock()
        .unwrap_or_else(|_| stop("trace lock"));
    let phase = NAMES[PHASE.load(Ordering::SeqCst) as usize];
    t.n += 1;
    let id = t.n;
    let path = path();
    if phase != "request" {
        t.tried += 1;
        t.max = t.max.max(ns as u64);
        t.slow += u64::from(ns >= 200_000_000);
    }
    if phase == "upload" && kind == "copy" {
        t.uploads += 1;
        t.bytes += bytes;
    }
    let Trace {
        file, row, epoch, ..
    } = &mut *t;
    if let Some(file) = file {
        let start_ns = offset_ns(*epoch, start);
        let written = if let Some(start_ns) = start_ns {
            pacing::line(
                file,
                row,
                pacing::mode(),
                format_args!(
                    "{{\"id\":{id},\"phase\":\"{phase}\",\"path\":\"{path}\",\"kind\":\"{kind}\",\"pipeline\":{pipe},\"bytes\":{bytes},\"start_ns\":{start_ns},\"ns\":{ns},\"limit_ns\":{limit},\"ok\":{ok}}}\n"
                ),
            )
        } else {
            pacing::line(
                file,
                row,
                pacing::mode(),
                format_args!(
                    "{{\"id\":{id},\"phase\":\"{phase}\",\"path\":\"{path}\",\"kind\":\"{kind}\",\"pipeline\":{pipe},\"bytes\":{bytes},\"ns\":{ns},\"limit_ns\":{limit},\"ok\":{ok}}}\n"
                ),
            )
        };
        if written.is_err() {
            stop("trace write")
        }
    }
    if (phase == "bundled" && ns >= 99_000_000)
        || ns == 0
        || (phase != "request" && ns > 250_000_000)
    {
        stop("submission outside admission range")
    }
}
pub(crate) fn info(v: &[Cmd]) -> (&'static str, u64, i64) {
    let mut pipe = -1;
    let mut k = "control";
    let mut n = 0;
    for c in v {
        let next = match c {
            Cmd::Copy { bytes, .. } => {
                n += bytes;
                "copy"
            }
            Cmd::Dispatch { pipeline, .. } => {
                pipe = i64::from(pipeline.0);
                "dispatch"
            }
            Cmd::Fill { .. } => "fill",
            _ => continue,
        };
        k = match (k, next) {
            ("control", _) => next,
            ("copy", "copy") => k,
            _ => "bundle",
        };
    }
    (k, n, if k == "bundle" { -1 } else { pipe })
}
/// Most bytes of copies that stay together in [`split`], as of one step of the upload.
pub(crate) const COPIES: u64 = 4 << 20;
/// Every command in a submission of its own. Only copies without a barrier between them stay
/// together, up to [`COPIES`]: they are not kernels, and one by one they mostly wait.
pub(crate) fn split(v: &[Vec<Cmd>]) -> Vec<Vec<Cmd>> {
    let mut out = Vec::new();
    for sub in v {
        let mut start = 0;
        let mut together = 0;
        for (i, c) in sub.iter().enumerate() {
            if let Cmd::Copy { bytes, .. } = c {
                together += bytes;
                if let Some(Cmd::Copy { bytes, .. }) = sub.get(i + 1)
                    && together + bytes <= COPIES
                {
                    continue;
                }
            }
            together = 0;
            if !matches!(c, Cmd::Barrier) {
                out.push(sub[start..=i].to_vec());
                start = i + 1;
            }
        }
        if start < sub.len() {
            if start == 0 {
                out.push(sub.clone())
            } else if let Some(last) = out.last_mut() {
                last.extend_from_slice(&sub[start..]);
            }
        }
    }
    out
}
pub(crate) fn budget(a: f64, f: f64) -> u64 {
    if !(a > 0. && f > 0.) {
        return 0;
    }
    (a.min(f).min(0.3) * 1e9) as u64
}
fn ready(n: u64, slow: u64, max: u64) -> bool {
    n > 0 && slow <= n / 1000 && max <= 250_000_000
}
/// The capabilities a module asks for, and its memory model.
pub(crate) fn capabilities(w: &[u32]) -> (Vec<u32>, u32) {
    let (mut caps, mut i) = (Vec::new(), 5);
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        match w[i] & 65535 {
            _ if n == 0 || i + n > w.len() => break,
            17 if n == 2 => caps.push(w[i + 1]),
            14 if n == 3 => return (caps, w[i + 2]),
            _ => (),
        }
        i += n;
    }
    (caps, 0)
}
// The exact server device enables neither shaderFloat16 nor cooperative matrices
// nor VulkanMemoryModel. Check the actual module, including the guard.
pub(crate) fn supported_module(w: &[u32], cooperative: bool, half_buffers: bool) -> bool {
    if !cooperative {
        return exact_module(w);
    }
    let mut i = 5;
    let (mut matrix, mut memory, mut half) = (false, false, false);
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            return false;
        }
        match w[i] & 65535 {
            10 if n > 1 => (), // OpExtension: constrained by the capability list
            11 if n > 2 => (), // OpExtInstImport
            17 if n == 2 => match w[i + 1] {
                // 64 and 67: ballot and clustered subgroup operations, checked where such a
                // kernel is chosen.
                1 | 61 | 63..=68 => (),
                9 => half = true,
                // 16-bit values in storage buffers.
                4433 if half_buffers => (),
                5345 => memory = true,
                6022 => matrix = true,
                _ => return false,
            },
            14 => {
                return n == 3
                    && w[i + 1] == 0
                    && match w[i + 2] {
                        1 => !matrix && !memory,
                        3 => matrix && memory && half,
                        _ => false,
                    };
            }
            _ => return false,
        }
        i += n;
    }
    false
}
/// Modules of the screened head, for a device opened with
/// [`crate::device::DeviceConfig::integer_dot`]: subgroup basics, arithmetic, ballot and shuffle
/// and packed byte dot products (all queried there), in the GLSL memory model.
pub(crate) fn supported_dot_module(w: &[u32]) -> bool {
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            return false;
        }
        match w[i] & 65535 {
            10 if n > 1 => (),
            11 if n > 2 => (),
            17 if n == 2 && matches!(w[i + 1], 1 | 61 | 63 | 64 | 65 | 6018 | 6019) => (),
            14 => return n == 3 && w[i + 1] == 0 && w[i + 2] == 1,
            _ => return false,
        }
        i += n;
    }
    false
}
fn exact_module(w: &[u32]) -> bool {
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        if n == 0 || i + n > w.len() {
            return false;
        }
        match w[i] & 65535 {
            17 if n != 2 || matches!(w[i + 1], 9 | 5345 | 5346 | 6022) => return false,
            14 => return n == 3 && w[i + 1] == 0 && w[i + 2] == 1,
            _ => (),
        }
        i += n;
    }
    false
}
#[test]
fn cooperative_modules_need_the_enabled_memory_model() {
    let mut w = vec![0; 5];
    for c in [1, 9, 5345, 6022] {
        w.extend([(2 << 16) | 17, c]);
    }
    w.extend([(3 << 16) | 14, 0, 3]);
    assert!(supported_module(&w, true, false));
    assert!(!supported_module(&w, false, false));
    w[6] = 67;
    assert!(supported_module(&w, true, false));
    w[10] = 5346;
    assert!(!supported_module(&w, true, false));
}
#[test]
fn dot_modules_allow_nothing_else() {
    let module = |caps: &[u32], model: u32| {
        let mut w = vec![0; 5];
        for c in caps {
            w.extend([(2 << 16) | 17, *c]);
        }
        w.extend([(3 << 16) | 14, 0, model]);
        w
    };
    let m = module(&[1, 61, 63, 64, 65, 6018, 6019], 1);
    assert!(supported_dot_module(&m));
    // Without the switch neither kind of device takes it.
    assert!(!supported_module(&m, true, false));
    // Shuffle, ballot and quad together, as the products for eight rows have them: with matrix
    // instructions or without.
    let quads = module(&[1, 61, 64, 65, 68], 1);
    assert!(supported_module(&quads, true, false) && supported_module(&quads, false, false));
    for c in [9, 5345, 6022, 6017] {
        assert!(!supported_dot_module(&module(&[1, c], 1)));
    }
    assert!(!supported_dot_module(&module(&[1], 3)));
    assert!(!supported_dot_module(&m[..m.len() - 1]));
}
#[test]
fn exact_only() {
    let mut w = vec![0; 5];
    w.extend([(2 << 16) | 17, 1, (3 << 16) | 14, 0, 1]);
    assert!(exact_module(&w));
    for cap in [9, 5345, 6022] {
        w[6] = cap;
        assert!(!exact_module(&w));
    }
}
#[test]
fn boundaries() {
    assert_eq!(budget(0.3, 0.0000000019), 1);
    assert_eq!(budget(0.0000000009, 0.3), 0);
    assert!(!ready(999, 1, 200_000_000));
    assert!(ready(1000, 1, 250_000_000));
    assert!(!ready(1000, 1, 250_000_001));
}
#[test]
fn order() {
    let c = Cmd::Timestamp { query: 1 };
    let seq = vec![vec![c.clone(), Cmd::Barrier, c]];
    let out = split(&seq);
    assert_eq!(out.len(), 2);
    assert_eq!(out.concat(), seq.concat());
}
fn offset_ns(epoch: Option<std::time::Instant>, submit: std::time::Instant) -> Option<u128> {
    epoch.map(|zero| submit.duration_since(zero).as_nanos())
}

#[cfg(test)]
#[test]
fn interval_clock() {
    use std::time::{Duration, Instant};
    let t = Instant::now();
    let submit = t + Duration::from_nanos(78_345);
    assert_eq!(offset_ns(None, submit), None);
    assert_eq!(offset_ns(Some(t), submit), Some(78_345));
}
#[test]
fn only_copies_stay_together_and_only_up_to_their_bound() {
    use crate::device::{BufferId, PipelineId};
    let copy = |bytes: u64| Cmd::Copy {
        src: BufferId(1),
        src_offset: 0,
        dst: BufferId(2),
        dst_offset: 0,
        bytes,
    };
    let run = || Cmd::Dispatch {
        pipeline: PipelineId(7),
        buffers: [BufferId(1); crate::device::BINDINGS],
        pc: [0; crate::device::PC_WORDS],
        grid: crate::device::GridSrc::Fixed([1, 1, 1]),
    };
    let steps = split(&[
        vec![
            copy(COPIES / 2),
            copy(COPIES / 2),
            copy(1),
            Cmd::Barrier,
            copy(2),
            run(),
            run(),
        ],
        vec![copy(COPIES + 1), copy(3), Cmd::Barrier],
    ]);
    let seen: Vec<_> = steps.iter().map(|s| info(s)).collect();
    assert_eq!(
        seen,
        [
            ("copy", COPIES, -1),
            ("copy", 1, -1),
            ("copy", 2, -1),
            ("dispatch", 0, 7),
            ("dispatch", 0, 7),
            ("copy", COPIES + 1, -1),
            ("copy", 3, -1),
        ]
    );
    // Nothing is lost, and a kernel shares a submission with nothing.
    assert_eq!(steps.iter().flatten().count(), 10);
    assert_eq!(info(&[copy(1), run()]).0, "bundle");
}
#[test]
fn prompt_mark_ends_with_its_scope() {
    assert_eq!(path(), "write");
    {
        let _prompt = Prompt::enter();
        assert_eq!(path(), "prompt");
    }
    assert_eq!(path(), "write");
}
#[test]
fn file_is_optional_not_admission() {
    // The audit state is process-wide. Exercise it in a separate test process.
    let exe = std::env::current_exe().unwrap();
    if std::env::var_os("MOE_TEST_TRACELESS_AUDIT").is_none() {
        let output = std::process::Command::new(exe)
            .args([
                "--exact",
                "audit::file_is_optional_not_admission",
                "--nocapture",
            ])
            .env("MOE_TEST_TRACELESS_AUDIT", "1")
            .output()
            .unwrap();
        assert!(output.status.success());
        let log = String::from_utf8_lossy(&output.stderr);
        assert!(log.contains(r#""event":"admitted","n":4"#), "{log}");
        assert!(log.contains(r#""event":"device_closed","n":5"#));
        return;
    }
    start_guarded(None, true).unwrap();
    assert!(active());
    assert!(TRACE.get().unwrap().lock().unwrap().file.is_none());
    assert_eq!(pacing::mode(), pacing::Mode::Direct);
    for i in 0..5 {
        assert_eq!(phase(), i);
        assert_eq!(single(), matches!(i, 1 | 2));
        assert_eq!(half(), i == 3);
        let info = if i == 0 {
            ("copy", 4, -1)
        } else {
            ("dispatch", 0, 1)
        };
        note(std::time::Instant::now(), 10, budget(0.3, 0.3), info, true);
        if i < 4 {
            advance();
        }
    }
    // A further proof between requests goes through the same three rounds.
    for round in 1..=3 {
        enter_round(round);
        assert_eq!((phase(), single(), half()), (round, round < 3, round == 3));
        leave_round();
        assert_eq!(phase(), 4);
    }
    complete();
}
#[cfg(unix)]
#[test]
fn a_safety_stop_runs_nothing_of_the_libraries() {
    // The driver cleans up at the exit of a process, while its threads may still translate
    // kernels. Here that ends the process with another code.
    extern "C" fn library() {
        // SAFETY: ends the process at once.
        unsafe { libc::_exit(99) }
    }
    if std::env::var_os("MOE_TEST_SAFETY_STOP").is_some() {
        // SAFETY: a function without arguments that lives as long as the process.
        assert_eq!(unsafe { libc::atexit(library) }, 0);
        stop("because")
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "audit::a_safety_stop_runs_nothing_of_the_libraries",
            "--nocapture",
        ])
        .env("MOE_TEST_SAFETY_STOP", "1")
        .output()
        .unwrap();
    let said = String::from_utf8_lossy(&output.stderr);
    assert!(said.contains("safety stop: because"), "{said}");
    assert_eq!(output.status.code(), Some(3), "{said}");
}
