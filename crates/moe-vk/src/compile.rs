//! GLSL to SPIR-V translation with a cache.
//!
//! Kernels are generated as GLSL text at run time, so they are translated at
//! run time too: by the `glslc` program (shaderc), found through the `GLSLC`
//! environment variable or the search path. Results are cached in memory and,
//! if a directory is given, on disk under a hash of the source text. A filled
//! cache directory makes the compiler unnecessary on the target machine.
//!
//! Building this crate needs neither `glslc` nor a Vulkan device.

use crate::error::{Error, Result};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

/// Bumped whenever compiler flags change, so stale cache files are ignored.
const CACHE_TAG: &str = "moe-vk-spv-1";

/// How often each source of SPIR-V was used.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompileStats {
    /// Served from memory.
    pub memory_hits: u32,
    /// Served from the cache directory.
    pub disk_hits: u32,
    /// Translated by `glslc`.
    pub compiled: u32,
}

/// A kernel the cache directory did not hold when it was asked for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheMiss {
    /// File name of the kernel in the cache, without `.spv` (the hash of its source).
    pub hash: String,
    /// The identifier in the first comment line of the source.
    pub id: String,
    /// The kernel was translated (and stored, if the cache can be written);
    /// `false`: no translation, it is still missing.
    pub compiled: bool,
}

/// A kernel a walk asked for, kept by [`Compiler::record_sources`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelSource {
    /// File name of its module in a kernel cache.
    pub module: String,
    /// The generated GLSL.
    pub glsl: String,
    /// Push constants that were no multiple of four in some dispatch of the walk, as bits
    /// ([`crate::kernels::Kernels::recorded`]).
    pub uneven: u16,
}

/// What modules read and write, by name ([`crate::cache_list::parse_access`]).
pub type AccessTable = HashMap<String, [crate::hazard::Access; crate::device::BINDINGS]>;

/// Translates and caches kernels.
#[derive(Debug)]
pub struct Compiler {
    cache_dir: Option<PathBuf>,
    glslc: String,
    memory: HashMap<u64, Vec<u32>>,
    pinned: Option<HashMap<String, Vec<u32>>>,
    /// Names of the list for a walk that does not read its modules ([`Compiler::set_listed`]).
    listed: Option<std::collections::HashSet<String>>,
    /// Usage statistics.
    pub stats: CompileStats,
    /// Kernels the cache lacked, in the order they were asked for.
    misses: Vec<CacheMiss>,
    /// A walk over the cache ([`Compiler::set_walk`]).
    walk: bool,
    /// The sources asked for, instead of translating them. Behind a lock because the
    /// kernels of the prefill path are translated through a shared reference.
    recorded: Option<std::sync::Mutex<Vec<KernelSource>>>,
    /// What the modules of the recorded sources read and write, where known.
    access: std::sync::Arc<AccessTable>,
    /// Products of the write path with one rounding per weight ([`crate::fuse`]).
    fuse: bool,
    /// Even row distances for kernels with matrix instructions ([`crate::even_rows`]).
    even_rows: bool,
    /// Weights of the write path past the caches ([`crate::weight_loads`]).
    weight_stream: bool,
    /// Kernels of it that the list has only without, by name.
    unstreamed: std::collections::BTreeSet<String>,
}

fn fnv1a64(text: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in CACHE_TAG.bytes().chain([0u8]).chain(text.bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(crate) fn words(bytes: &[u8]) -> Option<Vec<u32>> {
    if bytes.len() < 20 || !bytes.len().is_multiple_of(4) {
        return None;
    }
    let w: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    (w[0] == 0x0723_0203).then_some(w)
}

impl Compiler {
    /// Creates a compiler; `cache_dir` enables the disk cache.
    pub fn new(cache_dir: Option<PathBuf>) -> Compiler {
        Compiler {
            cache_dir,
            glslc: std::env::var("GLSLC").unwrap_or_else(|_| "glslc".to_string()),
            memory: HashMap::new(),
            pinned: None,
            listed: None,
            stats: CompileStats::default(),
            misses: Vec::new(),
            walk: false,
            recorded: None,
            access: Default::default(),
            fuse: false,
            even_rows: false,
            weight_stream: false,
            unstreamed: Default::default(),
        }
    }

    /// From now on keeps the source of every kernel that is asked for and
    /// translates none: each gets a kernel that does nothing. For a walk that
    /// writes down the sources; never on a device that computes.
    pub fn record_sources(&mut self) {
        self.recorded = Some(Default::default());
    }

    /// For [`Compiler::record_sources`]: what the modules read and write. The stand-ins say so
    /// too, so that the check for missing barriers sees the real accesses in a walk.
    pub fn set_access(&mut self, access: std::sync::Arc<AccessTable>) {
        self.access = access;
    }

    /// What [`Compiler::record_sources`] kept, once per source.
    pub fn recorded_sources(&self) -> Vec<KernelSource> {
        self.recorded.as_ref().map_or_else(Vec::new, |r| {
            r.lock().unwrap_or_else(|e| e.into_inner()).clone()
        })
    }

    /// Keeps a source and returns its stand-in: a kernel that does nothing and
    /// carries the number of the source plus one where SPIR-V names its
    /// generator, so that the device can tell which source a pipeline has.
    pub(crate) fn record(&self, hash: u64, coop: bool, glsl: &str) -> Option<Vec<u32>> {
        let mut list = self
            .recorded
            .as_ref()?
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let suffix = if coop { ".coop.spv" } else { ".spv" };
        let module = format!("{hash:016x}{suffix}");
        let access = self.access.get(&module).copied();
        let at = list
            .iter()
            .position(|s| s.module == module)
            .unwrap_or_else(|| {
                list.push(KernelSource {
                    module,
                    glsl: glsl.to_owned(),
                    uneven: 0,
                });
                list.len() - 1
            });
        let mut words = crate::device::EMPTY_KERNEL.to_vec();
        words[2] = at as u32 + 1;
        if let Some(a) = access {
            crate::hazard::declare(&mut words, &a);
        }
        Some(words)
    }

    /// The kernels the cache directory lacked so far, in the order they were
    /// asked for (once each).
    pub fn misses(&self) -> &[CacheMiss] {
        &self.misses
    }

    /// For a walk over a kernel cache on a device that runs nothing
    /// ([`crate::device::CacheWalk`]): a kernel that is missing in the cache
    /// and cannot be translated (no compiler: the walk only checks) does not
    /// end the walk. It is listed in [`Compiler::misses`] and stands as a
    /// kernel that does nothing, so that the walk finds every missing kernel
    /// in one go. Never set on a device that computes.
    pub fn set_walk(&mut self, walk: bool) {
        self.walk = walk;
    }

    /// Whether the `glslc` program can be started.
    pub fn glslc_available(&self) -> bool {
        Command::new(&self.glslc)
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    /// The directory of the kernel cache, if any.
    pub fn cache_dir(&self) -> Option<&std::path::Path> {
        self.cache_dir.as_deref()
    }

    /// Checks the cache directory against `list` ([`crate::cache_list`]) and
    /// keeps the verified words. From then on no file is opened again and no
    /// compiler is started.
    pub fn pin_replay(&mut self, list: &str) -> Result<usize> {
        let dir = self
            .cache_dir()
            .ok_or_else(|| Error::KernelCache("no directory given (--kernel-cache)".into()))?;
        let pinned = crate::cache_list::verify(dir, list)?;
        let n = pinned.len();
        self.pinned = Some(pinned);
        Ok(n)
    }
    /// The verified words of all kernels of the list ([`Compiler::pin_replay`]).
    /// As [`Compiler::pin_replay`], with stand-ins for the modules
    /// ([`crate::cache_list::stand_ins`]).
    pub fn pin_stand_ins(&mut self, list: &str, table: &str) -> Result<()> {
        self.pinned = Some(crate::cache_list::stand_ins(list, table)?);
        Ok(())
    }
    /// For a walk with a device profile that does not read the modules of its `list`: says which
    /// there are, so that the walk asks for the kernels a start asks for. Only what writes the
    /// list goes without.
    pub fn set_listed(&mut self, list: &str) -> Result<()> {
        self.listed = Some(crate::cache_list::names(list)?);
        Ok(())
    }

    /// Whether the list has this module; `None` without a list.
    fn lists(&self, module: &str) -> Option<bool> {
        let pinned = self.pinned.as_ref().map(|p| p.contains_key(module));
        pinned.or_else(|| self.listed.as_ref().map(|l| l.contains(module)))
    }

    pub fn pinned_modules(&self) -> Vec<Vec<u32>> {
        let entries = self.pinned.iter().flatten();
        entries.map(|(_, words)| words.clone()).collect()
    }
    pub(crate) fn pinned(&self, hash: u64, coop: bool) -> Option<Result<Vec<u32>>> {
        let entries = self.pinned.as_ref()?;
        let suffix = if coop { ".coop.spv" } else { ".spv" };
        let name = format!("{hash:016x}{suffix}");
        if !entries.contains_key(&name) && crate::audit::active() {
            eprintln!("kernel compile: unplanned replay module: {name}; offline compiler disabled");
            crate::audit::leave(2);
        }
        Some(
            entries
                .get(&name)
                .cloned()
                .ok_or_else(|| Error::Compile(format!("unplanned replay module: {name}"))),
        )
    }
    /// Switches [`crate::fuse`] on or off. Every product has to be asked for again after a
    /// change ([`crate::kernels::Kernels::set_fuse`]).
    pub(crate) fn set_fuse(&mut self, on: bool) {
        self.fuse = on;
        self.unstreamed.clear();
    }

    /// Whether [`crate::fuse`] is on.
    pub(crate) fn fuse(&self) -> bool {
        self.fuse
    }

    /// Switches [`crate::even_rows`] on or off. No output bit depends on it. Pipelines are kept by
    /// name, so [`crate::prefill::f16::pipeline`] gives the changed ones a name of their own.
    pub fn set_even_rows(&mut self, on: bool) {
        self.even_rows = on;
    }

    /// Whether [`crate::even_rows`] is on.
    pub(crate) fn even_rows(&self) -> bool {
        self.even_rows
    }

    /// Switches [`crate::weight_loads`] on or off. No output bit depends on it. Every kernel has to
    /// be asked for again after a change ([`crate::kernels::Kernels::set_weight_stream`]).
    pub fn set_weight_stream(&mut self, on: bool) {
        self.weight_stream = on;
        self.unstreamed.clear();
    }

    /// Whether [`crate::weight_loads`] is on.
    pub(crate) fn weight_stream(&self) -> bool {
        self.weight_stream
    }

    /// Covered kernels that run without it because the list has no such form of them.
    pub fn unstreamed(&self) -> &std::collections::BTreeSet<String> {
        &self.unstreamed
    }

    /// The source of a kernel that loads its weights past the caches, if that is wanted. The list
    /// of a device profile has the kernels of the profile in this form, not those of every other
    /// switch; as both forms give the same bits, a kernel it lacks runs as it is.
    fn stream(&mut self, glsl: &str) -> Option<String> {
        if !self.weight_stream {
            return None;
        }
        let source = crate::weight_loads::streamed(glsl)?;
        let module = format!("{:016x}.spv", fnv1a64(&source));
        if self.lists(&module) != Some(false) {
            return Some(source);
        }
        let name = glsl
            .lines()
            .find_map(|l| l.strip_prefix("// generated kernel: "));
        self.unstreamed.extend(name.map(str::to_owned));
        None
    }

    /// The source of a kernel with matrix instructions as the switches want it; `None`: as it is.
    pub(crate) fn matrix_source(&self, glsl: &str) -> Result<Option<String>> {
        match self.even_rows {
            true => crate::even_rows::even(glsl),
            false => Ok(None),
        }
    }

    /// Returns SPIR-V for a compute shader source.
    pub fn spirv(&mut self, glsl: &str) -> Result<Vec<u32>> {
        let fused = match self.fuse {
            true => crate::fuse::fused(glsl)?,
            false => None,
        };
        let glsl = fused.as_deref().unwrap_or(glsl);
        let streamed = self.stream(glsl);
        let glsl = streamed.as_deref().unwrap_or(glsl);
        let hash = fnv1a64(glsl);
        if let Some(words) = self.record(hash, false, glsl) {
            return Ok(words);
        }
        if let Some(result) = self.pinned(hash, false) {
            self.stats.memory_hits += 1;
            return result;
        }
        if let Some(w) = self.memory.get(&hash) {
            self.stats.memory_hits += 1;
            return Ok(w.clone());
        }
        let file = self
            .cache_dir
            .as_ref()
            .map(|d| d.join(format!("{hash:016x}.spv")));
        if let Some(w) = file
            .as_ref()
            .and_then(|f| std::fs::read(f).ok())
            .and_then(|b| words(&b))
        {
            self.stats.disk_hits += 1;
            self.memory.insert(hash, w.clone());
            return Ok(w);
        }
        // The kernel this cache lacks: named in the error and listed.
        let id = glsl
            .lines()
            .find(|l| l.starts_with("// "))
            .unwrap_or("")
            .trim_start_matches("// ")
            .to_string();
        let bytes = match self.run_glslc(glsl) {
            Ok(bytes) => bytes,
            Err(e) => {
                self.misses.push(CacheMiss {
                    hash: format!("{hash:016x}"),
                    id: id.clone(),
                    compiled: false,
                });
                if self.walk {
                    let w = crate::device::EMPTY_KERNEL.to_vec();
                    self.memory.insert(hash, w.clone());
                    return Ok(w);
                }
                return Err(Error::Compile(format!("kernel {hash:016x} `{id}`: {e}")));
            }
        };
        self.misses.push(CacheMiss {
            hash: format!("{hash:016x}"),
            id,
            compiled: true,
        });
        let mut w =
            words(&bytes).ok_or_else(|| Error::Compile("glslc produced no valid SPIR-V".into()))?;
        if let Some(bindings) = crate::weight_loads::listed(glsl) {
            crate::weight_loads::hint(&mut w, &bindings)?;
        }
        let bytes: Vec<u8> = w.iter().flat_map(|w| w.to_le_bytes()).collect();
        if let (Some(dir), Some(file)) = (&self.cache_dir, &file) {
            // A cache that cannot be written is not an error: the kernel works anyway.
            let _ = std::fs::create_dir_all(dir);
            let tmp = file.with_extension(format!("tmp{}", std::process::id()));
            if std::fs::write(&tmp, &bytes).is_ok() {
                let _ = std::fs::rename(&tmp, file);
            }
        }
        self.stats.compiled += 1;
        self.memory.insert(hash, w.clone());
        Ok(w)
    }

    fn run_glslc(&self, glsl: &str) -> Result<Vec<u8>> {
        let mut child = Command::new(&self.glslc)
            .args([
                "-fshader-stage=compute",
                "--target-env=vulkan1.1",
                "-O",
                "-o",
                "-",
                "-",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| {
                Error::Compile(format!(
                    "cannot start `{}` ({e}); install shaderc, set GLSLC, or provide a filled kernel cache directory",
                    self.glslc
                ))
            })?;
        // The sources are a few kilobytes and glslc reads all input before it
        // writes, so writing first and collecting afterwards cannot block.
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(glsl.as_bytes())
                .map_err(|e| Error::Compile(format!("write to glslc: {e}")))?;
        }
        let out = child
            .wait_with_output()
            .map_err(|e| Error::Compile(format!("wait for glslc: {e}")))?;
        if !out.status.success() {
            return Err(Error::Compile(format!(
                "glslc failed:\n{}",
                String::from_utf8_lossy(&out.stderr)
            )));
        }
        Ok(out.stdout)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_depends_on_text() {
        assert_ne!(fnv1a64("a"), fnv1a64("b"));
        assert_eq!(fnv1a64("a"), fnv1a64("a"));
    }

    #[test]
    fn rejects_non_spirv() {
        assert!(words(&[0u8; 24]).is_none());
        assert!(words(&[1, 2, 3]).is_none());
    }

    /// A compiler that cannot be started, as on a machine with a filled
    /// cache only.
    fn without_glslc() -> Compiler {
        Compiler {
            glslc: "/nonexistent/glslc".into(),
            ..Compiler::new(None)
        }
    }

    const KERNEL: &str = "#version 450\n// generated kernel: probe/a\nvoid main() {}\n";

    /// A kernel the cache lacks, without a compiler: an error that names it.
    #[test]
    fn a_missing_kernel_is_named() {
        let mut c = without_glslc();
        let e = c.spirv(KERNEL).unwrap_err().to_string();
        assert!(e.contains("generated kernel: probe/a"), "{e}");
        assert!(e.contains(&format!("{:016x}", fnv1a64(KERNEL))), "{e}");
        assert_eq!(c.misses().len(), 1);
        assert!(!c.misses()[0].compiled);
    }

    /// The same in a walk over the cache: listed, replaced by the kernel that
    /// does nothing, and the walk goes on to the next one.
    #[test]
    fn a_walk_lists_every_missing_kernel() {
        let mut c = without_glslc();
        c.set_walk(true);
        let other = KERNEL.replace("probe/a", "probe/b");
        for glsl in [KERNEL, other.as_str(), KERNEL] {
            assert_eq!(c.spirv(glsl).unwrap(), crate::device::EMPTY_KERNEL.to_vec());
        }
        let ids: Vec<&str> = c.misses().iter().map(|m| m.id.as_str()).collect();
        assert_eq!(
            ids,
            ["generated kernel: probe/a", "generated kernel: probe/b"],
            "each missing kernel once"
        );
        assert!(c.misses().iter().all(|m| !m.compiled));
        assert_eq!(c.misses()[0].hash, format!("{:016x}", fnv1a64(KERNEL)));
    }

    /// A pinned list has some kernels with their weights past the caches; the others run as they
    /// are and are named.
    #[test]
    fn a_kernel_that_is_not_listed_with_the_hint_runs_without() {
        let kernel = |name: &str| format!("// generated kernel: dense/{name}\nvoid main() {{}}\n");
        let [a, b] = ["a", "b"].map(kernel);
        let streamed = crate::weight_loads::streamed(&a).unwrap();
        let entry = |glsl: &str, word| (format!("{:016x}.spv", fnv1a64(glsl)), vec![word]);
        let mut c = without_glslc();
        c.pinned = Some([entry(&a, 1), entry(&b, 2), entry(&streamed, 3)].into());
        assert_eq!(
            (c.spirv(&a).unwrap(), c.spirv(&b).unwrap()),
            (vec![1], vec![2])
        );
        assert!(c.unstreamed().is_empty());
        c.set_weight_stream(true);
        assert_eq!(
            (c.spirv(&a).unwrap(), c.spirv(&b).unwrap()),
            (vec![3], vec![2])
        );
        assert_eq!(c.unstreamed().iter().collect::<Vec<_>>(), ["dense/b"]);
        c.set_weight_stream(false);
        assert_eq!(c.spirv(&a).unwrap(), vec![1]);
    }

    /// A walk that knows the list only by its names chooses like a start that read the modules.
    #[test]
    fn a_walk_that_knows_the_list_asks_for_the_same_kernels() {
        let kernel = |name: &str| format!("// generated kernel: dense/{name}\nvoid main() {{}}\n");
        let [a, b] = ["a", "b"].map(kernel);
        let streamed = crate::weight_loads::streamed(&a).unwrap();
        let module = |glsl: &str| format!("{:016x}.spv", fnv1a64(glsl));
        let asked = |list: Option<[String; 3]>| -> Vec<String> {
            let mut c = without_glslc();
            c.record_sources();
            c.listed = list.map(|l| l.into());
            c.set_weight_stream(true);
            for glsl in [&a, &b] {
                c.spirv(glsl).unwrap();
            }
            c.recorded_sources().into_iter().map(|s| s.module).collect()
        };
        let list = [&a, &b, &streamed].map(|s| module(s));
        assert_eq!(asked(Some(list)), [module(&streamed), module(&b)]);
        // Without a list, as when it is written: every covered kernel has the form.
        let other = crate::weight_loads::streamed(&b).unwrap();
        assert_eq!(asked(None), [module(&streamed), module(&other)]);
    }
}
