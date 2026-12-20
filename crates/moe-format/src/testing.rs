//! Helpers for tests and tools: write small safetensors files and header-only placeholders.
//!
//! Nothing in here is used by the loader. The functions exist so that tests of this crate and of
//! the crates built on it can create checkpoints on the fly instead of shipping binary fixtures.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Error, Result};
use crate::safetensors::Dtype;

/// Collects tensors and writes them as one well-formed safetensors file.
///
/// Tensors are stored back to back in insertion order and the header is padded with spaces to a
/// multiple of eight bytes, like the common writers do.
#[derive(Clone, Debug, Default)]
pub struct SafetensorsBuilder {
    tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
    metadata: Option<BTreeMap<String, String>>,
}

impl SafetensorsBuilder {
    /// Creates an empty builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a tensor from raw little-endian bytes.
    ///
    /// The byte length is not checked against dtype and shape, so that tests can also produce
    /// inconsistent files on purpose.
    pub fn tensor(
        &mut self,
        name: impl Into<String>,
        dtype: Dtype,
        shape: &[usize],
        bytes: impl Into<Vec<u8>>,
    ) -> &mut Self {
        self.tensors
            .push((name.into(), dtype, shape.to_vec(), bytes.into()));
        self
    }

    /// Adds an `F32` tensor.
    pub fn f32(&mut self, name: impl Into<String>, shape: &[usize], values: &[f32]) -> &mut Self {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensor(name, Dtype::F32, shape, bytes)
    }

    /// Adds a `BF16` tensor from raw 16-bit patterns.
    pub fn bf16_bits(
        &mut self,
        name: impl Into<String>,
        shape: &[usize],
        bits: &[u16],
    ) -> &mut Self {
        let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensor(name, Dtype::Bf16, shape, bytes)
    }

    /// Adds a `U8` tensor.
    pub fn u8(&mut self, name: impl Into<String>, shape: &[usize], values: &[u8]) -> &mut Self {
        self.tensor(name, Dtype::U8, shape, values.to_vec())
    }

    /// Adds one entry to the `__metadata__` map.
    pub fn metadata(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.metadata
            .get_or_insert_with(BTreeMap::new)
            .insert(key.into(), value.into());
        self
    }

    /// Serialises the file into memory.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        if let Some(metadata) = &self.metadata {
            header.insert(
                crate::safetensors::METADATA_KEY.to_string(),
                serde_json::json!(metadata),
            );
        }
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in &self.tensors {
            header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": dtype.name(),
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes.len()],
                }),
            );
            offset += bytes.len();
        }
        let mut json = serde_json::Value::Object(header).to_string().into_bytes();
        while !json.len().is_multiple_of(8) {
            json.push(b' ');
        }
        let mut out = Vec::with_capacity(8 + json.len() + offset);
        out.extend_from_slice(&(json.len() as u64).to_le_bytes());
        out.extend_from_slice(&json);
        for (_, _, _, bytes) in &self.tensors {
            out.extend_from_slice(bytes);
        }
        out
    }

    /// Writes the file to `path`.
    pub fn write(&self, path: impl AsRef<Path>) -> Result<()> {
        write_bytes(path.as_ref(), &self.to_bytes())
    }
}

/// Assembles a safetensors file from a raw header and raw data, without any validation.
///
/// Intended for tests that need deliberately broken files.
pub fn raw_file(header_json: &[u8], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + header_json.len() + data.len());
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(header_json);
    out.extend_from_slice(data);
    out
}

fn write_bytes(path: &Path, bytes: &[u8]) -> Result<()> {
    let io_error = |source| Error::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut writer = BufWriter::new(File::create(path).map_err(io_error)?);
    writer.write_all(bytes).map_err(io_error)?;
    writer.flush().map_err(io_error)
}

/// Writes a header-only placeholder of a safetensors file.
///
/// `header_prefix` is the real beginning of a file: the 8-byte length followed by the complete
/// JSON header (what two HTTP range requests deliver). The placeholder gets these bytes and is
/// then extended to `file_len` without writing data, which yields a sparse file on file systems
/// that support holes. The tensor data reads as zeros.
///
/// This makes header-level tools and tests work on checkpoints of any size without downloading
/// weights. If `file_len` is `None` the length is derived from the largest `data_offsets` end in
/// the header.
pub fn write_header_placeholder(
    path: impl AsRef<Path>,
    header_prefix: &[u8],
    file_len: Option<u64>,
) -> Result<u64> {
    let path = path.as_ref();
    let layout_error = |message: &str| Error::Layout {
        path: path.to_path_buf(),
        message: message.to_string(),
    };
    if header_prefix.len() < 8 {
        return Err(layout_error("header prefix is shorter than 8 bytes"));
    }
    let mut prefix = [0u8; 8];
    prefix.copy_from_slice(&header_prefix[..8]);
    let header_len = u64::from_le_bytes(prefix);
    if header_len != (header_prefix.len() - 8) as u64 {
        return Err(layout_error(
            "header prefix must be exactly the 8-byte length plus the JSON header",
        ));
    }
    let file_len = match file_len {
        Some(len) => len,
        None => {
            let value: serde_json::Value = serde_json::from_slice(&header_prefix[8..])
                .map_err(|e| layout_error(&format!("header is not JSON: {e}")))?;
            let data_end = value
                .as_object()
                .into_iter()
                .flatten()
                .filter_map(|(_, entry)| entry.get("data_offsets")?.get(1)?.as_u64())
                .max()
                .unwrap_or(0);
            header_prefix.len() as u64 + data_end
        }
    };
    if file_len < header_prefix.len() as u64 {
        return Err(layout_error("file length is smaller than the header"));
    }
    let io_error = |source| Error::Io {
        path: path.to_path_buf(),
        source,
    };
    let mut file = File::create(path).map_err(io_error)?;
    file.write_all(header_prefix).map_err(io_error)?;
    file.set_len(file_len).map_err(io_error)?;
    Ok(file_len)
}

/// A directory under the system temporary directory that is removed on drop.
///
/// The system temporary directory honours `TMPDIR`. Names are unique per process and call.
#[derive(Debug)]
pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    /// Creates a fresh directory whose name starts with `prefix`.
    pub fn new(prefix: &str) -> Result<Self> {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.subsec_nanos())
            .unwrap_or(0);
        let path =
            std::env::temp_dir().join(format!("{prefix}-{}-{unique}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&path).map_err(|source| Error::Io {
            path: path.clone(),
            source,
        })?;
        Ok(TempDir { path })
    }

    /// The directory path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Path of an entry inside the directory.
    pub fn join(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
