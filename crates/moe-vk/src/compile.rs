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

/// Translates and caches kernels.
#[derive(Debug)]
pub struct Compiler {
    cache_dir: Option<PathBuf>,
    glslc: String,
    memory: HashMap<u64, Vec<u32>>,
    pinned: Option<HashMap<String, Vec<u32>>>,
    /// Usage statistics.
    pub stats: CompileStats,
    /// Kernels the cache lacked, in the order they were asked for.
    misses: Vec<CacheMiss>,
    /// A walk over the cache ([`Compiler::set_walk`]).
    walk: bool,
}

fn fnv1a64(text: &str) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in CACHE_TAG.bytes().chain([0u8]).chain(text.bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn words(bytes: &[u8]) -> Option<Vec<u32>> {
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
            stats: CompileStats::default(),
            misses: Vec::new(),
            walk: false,
        }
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

    /// Validate every module of a recorded replay and keep the verified words.
    /// A sealed replay never reopens a file or launches a compiler.
    pub fn pin_replay(&mut self, manifest: &str) -> Result<usize> {
        let dir = self
            .cache_dir()
            .ok_or_else(|| Error::Compile("replay needs --cache-dir".into()))?;
        let mut pinned = HashMap::new();
        let mut bad = Vec::new();
        for line in manifest.lines() {
            let fields: Vec<_> = line.split_whitespace().collect();
            let [name, size, stamp] = fields.as_slice() else {
                return Err(Error::Compile("invalid replay manifest".into()));
            };
            let module = std::fs::read(dir.join(name)).ok().and_then(|b| {
                let hash = b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
                    (h ^ u64::from(*x)).wrapping_mul(0x0000_0100_0000_01b3)
                });
                if size.parse::<usize>().ok() != Some(b.len())
                    || u64::from_str_radix(stamp, 16).ok() != Some(hash)
                {
                    return None;
                }
                words(&b).filter(|w| crate::audit::supported_module(w, true))
            });
            match module {
                Some(w) => {
                    pinned.insert((*name).to_owned(), w);
                }
                None => bad.push(*name),
            }
        }
        if !bad.is_empty() || pinned.is_empty() {
            return Err(Error::Compile(format!(
                "replay cache: {} missing or invalid: {}",
                bad.len(),
                bad.join(", ")
            )));
        }
        let n = pinned.len();
        self.pinned = Some(pinned);
        Ok(n)
    }
    pub(crate) fn pinned(&self, hash: u64, coop: bool) -> Option<Result<Vec<u32>>> {
        let entries = self.pinned.as_ref()?;
        let suffix = if coop { ".coop.spv" } else { ".spv" };
        let name = format!("{hash:016x}{suffix}");
        if !entries.contains_key(&name) && crate::audit::active() {
            eprintln!("kernel compile: unplanned replay module: {name}; offline compiler disabled");
            std::process::exit(2);
        }
        Some(
            entries
                .get(&name)
                .cloned()
                .ok_or_else(|| Error::Compile(format!("unplanned replay module: {name}"))),
        )
    }
    /// Returns SPIR-V for a compute shader source.
    pub fn spirv(&mut self, glsl: &str) -> Result<Vec<u32>> {
        let hash = fnv1a64(glsl);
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
        let w =
            words(&bytes).ok_or_else(|| Error::Compile("glslc produced no valid SPIR-V".into()))?;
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
}
