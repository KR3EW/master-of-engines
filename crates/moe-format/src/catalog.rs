//! A catalog of tensors spread over one or more safetensors files.
//!
//! Large checkpoints are split into shards (`consolidated-00001-of-00004.safetensors`, ...). The
//! [`Catalog`] opens all shards, validates each one and offers a single name-to-tensor lookup in
//! constant time. Tensor bytes stay in the memory mappings of the files and are never copied.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::safetensors::{Dtype, ReadOptions, SafetensorsFile, TensorInfo};

/// A borrowed tensor: its header entry and its bytes inside the file mapping.
#[derive(Clone, Copy, Debug)]
pub struct TensorView<'a> {
    info: &'a TensorInfo,
    data: &'a [u8],
    file_index: usize,
}

impl<'a> TensorView<'a> {
    /// Tensor name.
    pub fn name(&self) -> &'a str {
        &self.info.name
    }

    /// Element type as stored.
    pub fn dtype(&self) -> Dtype {
        self.info.dtype
    }

    /// Shape as stored.
    pub fn shape(&self) -> &'a [usize] {
        &self.info.shape
    }

    /// The raw little-endian bytes of the tensor, a slice of the file mapping.
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// The validated header entry.
    pub fn info(&self) -> &'a TensorInfo {
        self.info
    }

    /// Index of the file within [`Catalog::files`] that holds the tensor.
    pub fn file_index(&self) -> usize {
        self.file_index
    }

    /// Number of stored elements.
    pub fn num_elements(&self) -> usize {
        self.data.len() / self.info.dtype.size()
    }
}

/// All tensors of a checkpoint, addressable by name.
#[derive(Debug)]
pub struct Catalog {
    files: Vec<SafetensorsFile>,
    index: HashMap<String, (u32, u32)>,
}

impl Catalog {
    /// Opens the given files with default [`ReadOptions`] and merges them into one catalog.
    ///
    /// Fails if any file is malformed or if a tensor name occurs in more than one file.
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        Self::open_with(paths, &ReadOptions::default())
    }

    /// Opens the given files with explicit options.
    pub fn open_with<P: AsRef<Path>>(paths: &[P], options: &ReadOptions) -> Result<Self> {
        let mut files = Vec::with_capacity(paths.len());
        for path in paths {
            files.push(SafetensorsFile::open_with(path, options)?);
        }
        Self::from_files(files)
    }

    /// Opens every weight file of a checkpoint directory.
    ///
    /// See [`find_weight_files`] for the selection rule.
    pub fn open_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::open(&find_weight_files(dir)?)
    }

    /// Builds a catalog from files that are already open.
    pub fn from_files(files: Vec<SafetensorsFile>) -> Result<Self> {
        let total: usize = files.iter().map(|f| f.header().len()).sum();
        let mut index = HashMap::with_capacity(total);
        for (file_index, file) in files.iter().enumerate() {
            for (tensor_index, info) in file.tensors().iter().enumerate() {
                let slot = (file_index as u32, tensor_index as u32);
                if let Some((first, _)) = index.insert(info.name.clone(), slot) {
                    return Err(Error::DuplicateTensor {
                        name: info.name.clone(),
                        first: files[first as usize].path().to_path_buf(),
                        second: file.path().to_path_buf(),
                    });
                }
            }
        }
        Ok(Catalog { files, index })
    }

    /// The underlying files in the order they were given.
    pub fn files(&self) -> &[SafetensorsFile] {
        &self.files
    }

    /// Number of tensors in all files.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// `true` if the catalog holds no tensor.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// `true` if a tensor of that name exists.
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Looks a tensor up by name in constant time.
    pub fn get(&self, name: &str) -> Option<TensorView<'_>> {
        let &(file_index, tensor_index) = self.index.get(name)?;
        let file = &self.files[file_index as usize];
        let info = &file.tensors()[tensor_index as usize];
        Some(TensorView {
            info,
            data: file.data(info),
            file_index: file_index as usize,
        })
    }

    /// Like [`Catalog::get`], but a missing tensor is an [`Error::TensorNotFound`].
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        self.get(name).ok_or_else(|| Error::TensorNotFound {
            name: name.to_string(),
        })
    }

    /// Iterates over all tensors, file by file, in header order.
    pub fn iter(&self) -> impl Iterator<Item = TensorView<'_>> {
        self.files
            .iter()
            .enumerate()
            .flat_map(|(file_index, file)| {
                file.tensors().iter().map(move |info| TensorView {
                    info,
                    data: file.data(info),
                    file_index,
                })
            })
    }

    /// Sum of the tensor bytes of all files (headers excluded).
    pub fn data_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.data_len()).sum()
    }

    /// Sum of the file sizes.
    pub fn file_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.file_len()).sum()
    }
}

/// Finds the weight files of a checkpoint directory.
///
/// The Mistral layout names its weights `consolidated.safetensors` or, when sharded,
/// `consolidated-00001-of-00004.safetensors` and so on. The rule is:
///
/// 1. take all files named `consolidated*.safetensors`;
/// 2. if there is none, take all `*.safetensors` files;
/// 3. if shard names of the form `...-AAAAA-of-BBBBB.safetensors` are present, every shard from
///    1 to B must exist, otherwise the directory is rejected (typical for an unfinished download).
///
/// The result is sorted by file name.
pub fn find_weight_files(dir: impl AsRef<Path>) -> Result<Vec<PathBuf>> {
    let dir = dir.as_ref();
    let io_error = |source| Error::Io {
        path: dir.to_path_buf(),
        source,
    };
    let mut all = Vec::new();
    for entry in std::fs::read_dir(dir).map_err(io_error)? {
        let entry = entry.map_err(io_error)?;
        let path = entry.path();
        let is_weights = path.extension().is_some_and(|e| e == "safetensors");
        // `metadata` follows symlinks, which is what a model cache with linked blobs needs.
        if is_weights
            && std::fs::metadata(&path)
                .map(|m| m.is_file())
                .unwrap_or(false)
        {
            all.push(path);
        }
    }
    let file_name = |p: &PathBuf| {
        p.file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default()
    };
    let consolidated: Vec<PathBuf> = all
        .iter()
        .filter(|p| file_name(p).starts_with("consolidated"))
        .cloned()
        .collect();
    let mut files = if consolidated.is_empty() {
        all
    } else {
        consolidated
    };
    if files.is_empty() {
        return Err(Error::Layout {
            path: dir.to_path_buf(),
            message: "no .safetensors files found".to_string(),
        });
    }
    files.sort();

    // Shard completeness: collect "<stem>-AAAAA-of-BBBBB" names and compare per stem.
    let mut shard_sets: HashMap<(String, u32), Vec<u32>> = HashMap::new();
    for path in &files {
        let name = file_name(path);
        if let Some((stem, index, count)) = parse_shard_name(&name) {
            shard_sets.entry((stem, count)).or_default().push(index);
        }
    }
    for ((stem, count), mut present) in shard_sets {
        present.sort_unstable();
        present.dedup();
        let missing: Vec<String> = (1..=count)
            .filter(|i| present.binary_search(i).is_err())
            .take(8)
            .map(|i| i.to_string())
            .collect();
        if !missing.is_empty() {
            return Err(Error::Layout {
                path: dir.to_path_buf(),
                message: format!(
                    "shard(s) {} of {count} of {stem:?} missing (incomplete download?)",
                    missing.join(", ")
                ),
            });
        }
    }
    Ok(files)
}

/// Splits `stem-00002-of-00004.safetensors` into `("stem", 2, 4)`.
fn parse_shard_name(name: &str) -> Option<(String, u32, u32)> {
    let base = name.strip_suffix(".safetensors")?;
    let (rest, count) = base.rsplit_once("-of-")?;
    let (stem, index) = rest.rsplit_once('-')?;
    let all_digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !all_digits(count) || !all_digits(index) {
        return None;
    }
    Some((stem.to_string(), index.parse().ok()?, count.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_names() {
        assert_eq!(
            parse_shard_name("consolidated-00002-of-00004.safetensors"),
            Some(("consolidated".to_string(), 2, 4))
        );
        assert_eq!(parse_shard_name("consolidated.safetensors"), None);
        assert_eq!(parse_shard_name("a-x-of-00004.safetensors"), None);
        assert_eq!(parse_shard_name("a-1-of-99999999999999.safetensors"), None);
    }
}
