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

/// Translates and caches kernels.
#[derive(Debug)]
pub struct Compiler {
    cache_dir: Option<PathBuf>,
    glslc: String,
    memory: HashMap<u64, Vec<u32>>,
    /// Usage statistics.
    pub stats: CompileStats,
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
            stats: CompileStats::default(),
        }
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

    /// Returns SPIR-V for a compute shader source.
    pub fn spirv(&mut self, glsl: &str) -> Result<Vec<u32>> {
        let hash = fnv1a64(glsl);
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
        let bytes = self.run_glslc(glsl)?;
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
}
