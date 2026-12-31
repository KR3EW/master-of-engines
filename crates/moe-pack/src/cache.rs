//! Reading pack cache files. The format is described in `docs/formats/pack-cache.md`.
//!
//! A cache consists of one or more part files. Every part is self-contained: a fixed preamble
//! of 128 bytes, a JSON header, and a data region that starts at a multiple of 4096 bytes and
//! holds the code and scale planes of the tensors of that part.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest as _, Sha256};

use crate::codec;
use crate::digest::Digest;
use crate::error::{CacheError, Error, Result};
use crate::format::{DATA_ALIGN, Layout, PackFormat, SCALE_EXP_RANGE};
use crate::key::{CacheKey, FORMAT_VERSION, cache_file_name};
use crate::recipe::Recipe;

/// First eight bytes of every part file.
pub const MAGIC: [u8; 8] = *b"MOEPACK\0";

/// Length of the fixed preamble in bytes.
pub const PREAMBLE_LEN: usize = 128;

/// Upper bound for the header JSON a reader accepts.
pub const MAX_HEADER_LEN: u64 = 256 * 1024 * 1024;

/// One tensor in the table of a part. Offsets are relative to the data region of the part.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEntry {
    /// Name of the weight tensor in the source checkpoint.
    pub name: String,
    /// Packed format.
    pub format: PackFormat,
    /// Logical shape, as in the checkpoint.
    pub shape: Vec<usize>,
    /// Offset of the code plane, a multiple of 4096.
    pub code_offset: u64,
    /// Length of the code plane: rows times `code_row_stride`.
    pub code_length: u64,
    /// Distance between rows of the code plane, a multiple of 64.
    pub code_row_stride: u64,
    /// Offset of the scale plane, a multiple of 4096.
    pub scale_offset: u64,
    /// Length of the scale plane: rows times `scale_row_stride`.
    pub scale_length: u64,
    /// Distance between rows of the scale plane, a multiple of 8.
    pub scale_row_stride: u64,
    /// Exponent offset of the block scales of the integer formats (`Layout::scale_exp`);
    /// 0 for the other formats.
    pub scale_exp: i32,
    /// Checksum of both planes, see [`plane_digest`].
    pub sha256: Digest,
}

/// The JSON header of a part.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Header {
    /// What the cache was built from.
    pub key: CacheKey,
    /// Identifier of the key, see [`CacheKey::id`].
    pub key_id: Digest,
    /// The recipe, for inspection. Its hash is part of the key.
    pub recipe: Recipe,
    /// Index of this part, starting at 0.
    pub part_index: u32,
    /// Number of parts of the cache.
    pub part_count: u32,
    /// The tensors stored in this part.
    pub tensors: Vec<TensorEntry>,
}

/// Builds the 128-byte preamble for a header and the file geometry.
pub(crate) fn encode_preamble(
    header_json: &[u8],
    data_offset: u64,
    file_len: u64,
) -> [u8; PREAMBLE_LEN] {
    let mut preamble = [0u8; PREAMBLE_LEN];
    preamble[0..8].copy_from_slice(&MAGIC);
    preamble[8..12].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    preamble[12..16].copy_from_slice(&(PREAMBLE_LEN as u32).to_le_bytes());
    preamble[16..24].copy_from_slice(&(header_json.len() as u64).to_le_bytes());
    preamble[24..32].copy_from_slice(&data_offset.to_le_bytes());
    preamble[32..40].copy_from_slice(&file_len.to_le_bytes());
    preamble[40..72].copy_from_slice(&Sha256::digest(header_json));
    preamble
}

/// Serialises a header and pads it with spaces to `min_len` bytes. The packer fixes the header
/// length before the weights are read; the only field whose width is not known then is
/// `scale_exp`, so the JSON is planned with its widest value and padded.
pub(crate) fn header_json(header: &Header, min_len: usize) -> Result<Vec<u8>> {
    let mut json = serde_json::to_vec(header)
        .map_err(|e| Error::Codec(format!("cannot serialise the cache header: {e}")))?;
    if json.len() < min_len {
        json.resize(min_len, b' ');
    }
    Ok(json)
}

/// Assembles a complete part file in memory from a header and its data region: preamble,
/// header JSON, zero padding up to the next multiple of 4096, data.
///
/// The packer writes parts incrementally and does not use this; it exists for tools and for
/// tests that need hand-made files. Nothing is validated here, [`parse_part`] does that.
pub fn encode_part(header: &Header, data: &[u8]) -> Result<Vec<u8>> {
    let json = header_json(header, 0)?;
    let data_offset = (PREAMBLE_LEN + json.len()).next_multiple_of(DATA_ALIGN as usize);
    let file_len = data_offset + data.len();
    let mut bytes = Vec::with_capacity(file_len);
    bytes.extend_from_slice(&encode_preamble(&json, data_offset as u64, file_len as u64));
    bytes.extend_from_slice(&json);
    bytes.resize(data_offset, 0);
    bytes.extend_from_slice(data);
    Ok(bytes)
}

/// A validated part: header, start of the data region, layout of every tensor.
#[derive(Clone, Debug)]
pub struct ParsedPart {
    /// The header.
    pub header: Header,
    /// Offset of the data region in the file.
    pub data_offset: usize,
    /// Layout of every tensor, in table order.
    pub layouts: Vec<Layout>,
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    let mut raw = [0u8; 4];
    raw.copy_from_slice(&bytes[at..at + 4]);
    u32::from_le_bytes(raw)
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&bytes[at..at + 8]);
    u64::from_le_bytes(raw)
}

/// Validates the bytes of a part file: preamble, header checksum, header and tensor table.
///
/// After this succeeds every plane of every tensor lies inside `bytes`, planes do not overlap,
/// and their sizes are exactly what format and shape require. The data itself is not read;
/// [`PackCache::verify`] checks it against the checksums.
pub fn parse_part(bytes: &[u8]) -> std::result::Result<ParsedPart, CacheError> {
    let actual = bytes.len() as u64;
    if bytes.len() < PREAMBLE_LEN {
        if bytes.len() >= MAGIC.len() && bytes[..MAGIC.len()] != MAGIC {
            return Err(CacheError::BadMagic);
        }
        return Err(CacheError::Truncated {
            expected: PREAMBLE_LEN as u64,
            actual,
        });
    }
    if bytes[..8] != MAGIC {
        return Err(CacheError::BadMagic);
    }
    let version = read_u32(bytes, 8);
    if version != FORMAT_VERSION {
        return Err(CacheError::UnsupportedVersion(version));
    }
    let preamble_len = read_u32(bytes, 12);
    if preamble_len as usize != PREAMBLE_LEN {
        return Err(CacheError::Preamble(format!(
            "preamble length {preamble_len}, expected {PREAMBLE_LEN}"
        )));
    }
    if bytes[72..PREAMBLE_LEN].iter().any(|&b| b != 0) {
        return Err(CacheError::Preamble(
            "reserved bytes are not zero".to_string(),
        ));
    }
    let header_len = read_u64(bytes, 16);
    let data_offset = read_u64(bytes, 24);
    let file_len = read_u64(bytes, 32);
    if header_len > MAX_HEADER_LEN {
        return Err(CacheError::Preamble(format!(
            "header length {header_len} exceeds the limit of {MAX_HEADER_LEN}"
        )));
    }
    let header_end = PREAMBLE_LEN as u64 + header_len;
    // The data region starts at the first multiple of 4096 after the header, nowhere else.
    if Some(data_offset) != header_end.checked_next_multiple_of(DATA_ALIGN) {
        return Err(CacheError::Preamble(format!(
            "data offset {data_offset} is not the first multiple of {DATA_ALIGN} after the \
             header end {header_end}"
        )));
    }
    if file_len < data_offset {
        return Err(CacheError::Preamble(format!(
            "file length {file_len} is smaller than the data offset {data_offset}"
        )));
    }
    if actual < file_len {
        return Err(CacheError::Truncated {
            expected: file_len,
            actual,
        });
    }
    if actual > file_len {
        return Err(CacheError::Preamble(format!(
            "file has {actual} bytes, the preamble says {file_len}"
        )));
    }
    // All three fit into usize: they are bounded by the length of `bytes`.
    let header_json = &bytes[PREAMBLE_LEN..header_end as usize];
    if Sha256::digest(header_json).as_slice() != &bytes[40..72] {
        return Err(CacheError::HeaderChecksum);
    }
    let header: Header =
        serde_json::from_slice(header_json).map_err(|e| CacheError::HeaderJson(e.to_string()))?;
    if header.key.format_version != version {
        return Err(CacheError::HeaderJson(format!(
            "header says format version {}, preamble says {version}",
            header.key.format_version
        )));
    }
    if header.key_id != header.key.id() {
        return Err(CacheError::HeaderJson(
            "key identifier does not belong to the key".to_string(),
        ));
    }
    if header.recipe.hash() != header.key.recipe_hash {
        return Err(CacheError::HeaderJson(
            "embedded recipe does not match the recipe hash of the key".to_string(),
        ));
    }
    if header.part_count == 0 || header.part_index >= header.part_count {
        return Err(CacheError::HeaderJson(format!(
            "part {} of {}",
            header.part_index, header.part_count
        )));
    }

    let data_len = file_len - data_offset;
    let mut layouts = Vec::with_capacity(header.tensors.len());
    let mut planes: Vec<(u64, u64, usize)> = Vec::with_capacity(header.tensors.len() * 2);
    let mut names = std::collections::HashSet::with_capacity(header.tensors.len());
    for (index, entry) in header.tensors.iter().enumerate() {
        let table = |message: String| CacheError::Table(format!("`{}`: {message}", entry.name));
        if !names.insert(entry.name.as_str()) {
            return Err(table("listed twice".to_string()));
        }
        if entry.format == PackFormat::Keep {
            return Err(table("format `keep` has no data".to_string()));
        }
        let layout = Layout::new(entry.format, &entry.shape)
            .map_err(|e| table(e.to_string()))?
            .with_scale_exp(entry.scale_exp);
        let exp_valid = match entry.format.int_bits() {
            Some(_) => SCALE_EXP_RANGE.contains(&entry.scale_exp),
            None => entry.scale_exp == 0,
        };
        if !exp_valid {
            return Err(table(format!(
                "scale_exp {} is not valid for format {}",
                entry.scale_exp, entry.format
            )));
        }
        let expected = [
            ("code_length", layout.code_len() as u64, entry.code_length),
            (
                "code_row_stride",
                layout.code_row_stride as u64,
                entry.code_row_stride,
            ),
            (
                "scale_length",
                layout.scale_len() as u64,
                entry.scale_length,
            ),
            (
                "scale_row_stride",
                layout.scale_row_stride as u64,
                entry.scale_row_stride,
            ),
        ];
        for (field, expected, found) in expected {
            if expected != found {
                return Err(table(format!(
                    "{field} is {found}, format {} and shape {:?} need {expected}",
                    entry.format, entry.shape
                )));
            }
        }
        for (what, offset, length) in [
            ("code", entry.code_offset, entry.code_length),
            ("scale", entry.scale_offset, entry.scale_length),
        ] {
            if !offset.is_multiple_of(DATA_ALIGN) {
                return Err(table(format!(
                    "{what} plane offset {offset} is not a multiple of {DATA_ALIGN}"
                )));
            }
            match offset.checked_add(length) {
                Some(end) if end <= data_len => {}
                _ => {
                    return Err(table(format!(
                        "{what} plane {offset}+{length} lies outside the data region of \
                         {data_len} bytes"
                    )));
                }
            }
            if length > 0 {
                planes.push((offset, length, index));
            }
        }
        layouts.push(layout);
    }
    planes.sort_unstable();
    for pair in planes.windows(2) {
        let ((offset, length, first), (next, _, second)) = (pair[0], pair[1]);
        if offset + length > next {
            return Err(CacheError::Table(format!(
                "planes of `{}` and `{}` overlap",
                header.tensors[first].name, header.tensors[second].name
            )));
        }
    }
    Ok(ParsedPart {
        header,
        data_offset: data_offset as usize,
        layouts,
    })
}

struct Part {
    path: PathBuf,
    map: Mmap,
    parsed: ParsedPart,
}

/// An opened pack cache: all parts memory-mapped, tensors addressable by name.
pub struct PackCache {
    parts: Vec<Part>,
    index: HashMap<String, (usize, usize)>,
}

/// The same files of the same key.
impl PartialEq for PackCache {
    fn eq(&self, other: &Self) -> bool {
        let id = |c: &PackCache| -> Vec<(PathBuf, Digest)> {
            let part = |p: &Part| (p.path.clone(), p.parsed.header.key_id);
            c.parts.iter().map(part).collect()
        };
        id(self) == id(other)
    }
}

impl std::fmt::Debug for PackCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PackCache")
            .field("parts", &self.parts.len())
            .field("tensors", &self.index.len())
            .finish()
    }
}

/// A packed tensor inside an opened cache.
#[derive(Clone, Copy, Debug)]
pub struct PackedTensor<'a> {
    entry: &'a TensorEntry,
    layout: Layout,
    part: usize,
    codes: &'a [u8],
    scales: &'a [u8],
}

impl<'a> PackedTensor<'a> {
    /// Name of the tensor.
    pub fn name(&self) -> &'a str {
        &self.entry.name
    }

    /// Packed format.
    pub fn format(&self) -> PackFormat {
        self.entry.format
    }

    /// Logical shape.
    pub fn shape(&self) -> &'a [usize] {
        &self.entry.shape
    }

    /// Storage layout (rows, strides).
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Table entry of the tensor.
    pub fn entry(&self) -> &'a TensorEntry {
        self.entry
    }

    /// Index of the part file that holds the tensor.
    pub fn part(&self) -> usize {
        self.part
    }

    /// The code plane, a slice of the file mapping. Starts at a multiple of 4096 in the file.
    pub fn codes(&self) -> &'a [u8] {
        self.codes
    }

    /// The scale plane, a slice of the file mapping.
    pub fn scales(&self) -> &'a [u8] {
        self.scales
    }

    /// Decodes the whole tensor to `f32`, row-major.
    pub fn decode_f32(&self) -> Result<Vec<f32>> {
        codec::decode_tensor(&self.layout, self.codes, self.scales)
    }

    /// Decodes `rows` rows starting at `first_row` into `out` (`rows * cols` values).
    pub fn decode_rows_into(&self, first_row: usize, rows: usize, out: &mut [f32]) -> Result<()> {
        let end = first_row
            .checked_add(rows)
            .filter(|&end| end <= self.layout.rows);
        let Some(end) = end else {
            return Err(Error::Codec(format!(
                "rows {first_row}+{rows} exceed the {} rows of `{}`",
                self.layout.rows,
                self.name()
            )));
        };
        let codes =
            &self.codes[first_row * self.layout.code_row_stride..end * self.layout.code_row_stride];
        let scales = &self.scales
            [first_row * self.layout.scale_row_stride..end * self.layout.scale_row_stride];
        codec::decode_rows(&self.layout, codes, scales, out)
    }
}

fn open_part(path: &Path) -> Result<Part> {
    let file = File::open(path).map_err(|e| Error::io(path, e))?;
    let len = file.metadata().map_err(|e| Error::io(path, e))?.len();
    if len < PREAMBLE_LEN as u64 {
        // Do not map tiny or empty files (an empty mapping is an error on some systems).
        let mut head = Vec::new();
        use std::io::Read;
        (&file)
            .take(PREAMBLE_LEN as u64)
            .read_to_end(&mut head)
            .map_err(|e| Error::io(path, e))?;
        return match parse_part(&head) {
            Err(kind) => Err(Error::cache(path, kind)),
            Ok(_) => Err(Error::cache(
                path,
                CacheError::Truncated {
                    expected: PREAMBLE_LEN as u64,
                    actual: len,
                },
            )),
        };
    }
    // SAFETY: the mapping is read-only and private to this process. As with every file mapping,
    // the file must not be truncated by another process while it is mapped; cache files are
    // written to a temporary name and renamed into place, never modified afterwards.
    let map = unsafe { Mmap::map(&file) }.map_err(|e| Error::io(path, e))?;
    let parsed = parse_part(&map).map_err(|kind| Error::cache(path, kind))?;
    Ok(Part {
        path: path.to_path_buf(),
        map,
        parsed,
    })
}

impl PackCache {
    /// Opens the cache whose first part is `first_part`, and all further parts next to it.
    /// Checks every header and tensor table but not the key; see [`PackCache::check_key`].
    pub fn open_path(first_part: impl AsRef<Path>) -> Result<Self> {
        let first_path = first_part.as_ref();
        let first = open_part(first_path)?;
        let header = &first.parsed.header;
        if header.part_index != 0 {
            return Err(Error::cache(
                first_path,
                CacheError::Part(format!(
                    "this is part {} of {}, open part 0",
                    header.part_index, header.part_count
                )),
            ));
        }
        let dir = first_path.parent().unwrap_or(Path::new("."));
        let (key_id, key, count) = (header.key_id, header.key.clone(), header.part_count);
        let recipe_name = header.recipe.name.clone();
        let mut parts = vec![first];
        for index in 1..count as usize {
            let path = dir.join(cache_file_name(&recipe_name, &key_id, index));
            let part = open_part(&path)?;
            let header = &part.parsed.header;
            let problem = if header.key_id != key_id || header.key != key {
                Some("belongs to a different cache key".to_string())
            } else if header.part_index as usize != index || header.part_count != count {
                Some(format!(
                    "is part {} of {}, expected part {index} of {count}",
                    header.part_index, header.part_count
                ))
            } else {
                None
            };
            if let Some(problem) = problem {
                return Err(Error::cache(path, CacheError::Part(problem)));
            }
            parts.push(part);
        }
        let mut index = HashMap::new();
        for (part_index, part) in parts.iter().enumerate() {
            for (tensor_index, entry) in part.parsed.header.tensors.iter().enumerate() {
                if index
                    .insert(entry.name.clone(), (part_index, tensor_index))
                    .is_some()
                {
                    return Err(Error::cache(
                        &part.path,
                        CacheError::Part(format!("`{}` is stored in two parts", entry.name)),
                    ));
                }
            }
        }
        Ok(PackCache { parts, index })
    }

    /// Opens the cache for `key` in `dir` and checks that it was built for exactly this key.
    ///
    /// Fails with an I/O error of kind `NotFound` if there is no cache for this key (the key
    /// identifier is part of the file name), and with [`CacheError::KeyMismatch`] if a file of
    /// that name exists but was built from something else.
    pub fn open(dir: impl AsRef<Path>, recipe: &Recipe, key: &CacheKey) -> Result<Self> {
        let path = dir
            .as_ref()
            .join(cache_file_name(&recipe.name, &key.id(), 0));
        let cache = PackCache::open_path(path)?;
        cache.check_key(key)?;
        Ok(cache)
    }

    /// Like [`PackCache::open`], but `Ok(None)` if there is no cache file for this key.
    pub fn find(dir: impl AsRef<Path>, recipe: &Recipe, key: &CacheKey) -> Result<Option<Self>> {
        match PackCache::open(dir, recipe, key) {
            Ok(cache) => Ok(Some(cache)),
            Err(Error::Io { source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Fails with [`CacheError::KeyMismatch`], naming the first differing field, unless the
    /// cache was built for exactly `expected`.
    pub fn check_key(&self, expected: &CacheKey) -> Result<()> {
        match expected.first_difference(self.key()) {
            None => Ok(()),
            Some((field, expected, found)) => Err(Error::cache(
                &self.parts[0].path,
                CacheError::KeyMismatch {
                    field,
                    expected,
                    found,
                },
            )),
        }
    }

    /// The header of the first part.
    pub fn header(&self) -> &Header {
        &self.parts[0].parsed.header
    }

    /// The key the cache was built for.
    pub fn key(&self) -> &CacheKey {
        &self.header().key
    }

    /// The recipe the cache was built with.
    pub fn recipe(&self) -> &Recipe {
        &self.header().recipe
    }

    /// Number of part files.
    pub fn part_count(&self) -> usize {
        self.parts.len()
    }

    /// The checksum of the header of every part, from its preamble. [`parse_part`] compared it.
    pub(crate) fn header_digests(&self) -> Vec<Digest> {
        let of = |part: &Part| {
            let mut digest = Digest::default();
            digest.0.copy_from_slice(&part.map[40..72]);
            digest
        };
        self.parts.iter().map(of).collect()
    }

    /// Paths of the part files.
    pub fn paths(&self) -> impl Iterator<Item = &Path> {
        self.parts.iter().map(|part| part.path.as_path())
    }

    /// Total size of all part files in bytes.
    pub fn file_bytes(&self) -> u64 {
        self.parts.iter().map(|part| part.map.len() as u64).sum()
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// `true` if the cache holds no tensor.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// The data region of a part: one contiguous byte range that can be handed to a GPU buffer.
    pub fn part_data(&self, part: usize) -> Option<&[u8]> {
        let part = self.parts.get(part)?;
        Some(&part.map[part.parsed.data_offset..])
    }

    fn tensor_at(&self, part_index: usize, tensor_index: usize) -> PackedTensor<'_> {
        let part = &self.parts[part_index];
        let entry = &part.parsed.header.tensors[tensor_index];
        let data = &part.map[part.parsed.data_offset..];
        // Bounds were validated by `parse_part`.
        let codes =
            &data[entry.code_offset as usize..(entry.code_offset + entry.code_length) as usize];
        let scales =
            &data[entry.scale_offset as usize..(entry.scale_offset + entry.scale_length) as usize];
        PackedTensor {
            entry,
            layout: part.parsed.layouts[tensor_index],
            part: part_index,
            codes,
            scales,
        }
    }

    /// Looks up a tensor by the name of its weight in the source checkpoint.
    pub fn tensor(&self, name: &str) -> Option<PackedTensor<'_>> {
        let &(part, tensor) = self.index.get(name)?;
        Some(self.tensor_at(part, tensor))
    }

    /// All tensors, part by part in table order.
    pub fn tensors(&self) -> impl Iterator<Item = PackedTensor<'_>> {
        self.parts.iter().enumerate().flat_map(move |(p, part)| {
            (0..part.parsed.header.tensors.len()).map(move |t| self.tensor_at(p, t))
        })
    }

    /// Reads all data and compares it with the checksums of the tensor tables.
    pub fn verify(&self) -> Result<()> {
        let tensors: Vec<PackedTensor<'_>> = self.tensors().collect();
        tensors.par_iter().try_for_each(|tensor| {
            if plane_digest(tensor.codes, tensor.scales) == tensor.entry.sha256 {
                Ok(())
            } else {
                Err(Error::cache(
                    &self.parts[tensor.part].path,
                    CacheError::DataChecksum {
                        tensor: tensor.name().to_string(),
                    },
                ))
            }
        })
    }
}

/// Size of the pieces the planes are cut into for the checksum.
pub const CHECKSUM_PIECE: usize = 4 << 20;

/// Checksum of a packed tensor, built so that it can be computed on all cores:
///
/// ```text
/// SHA-256( "moe-pack planes v1" || code_len as u64 LE || scale_len as u64 LE
///          || SHA-256(piece) for every 4 MiB piece of the code plane, in order
///          || SHA-256(piece) for every 4 MiB piece of the scale plane, in order )
/// ```
///
/// The last piece of a plane may be shorter; an empty plane has no piece.
pub fn plane_digest(codes: &[u8], scales: &[u8]) -> Digest {
    let pieces: Vec<[u8; 32]> = codes
        .par_chunks(CHECKSUM_PIECE)
        .chain(scales.par_chunks(CHECKSUM_PIECE))
        .map(|piece| Sha256::digest(piece).into())
        .collect();
    let mut hasher = Sha256::new();
    hasher.update(b"moe-pack planes v1");
    hasher.update((codes.len() as u64).to_le_bytes());
    hasher.update((scales.len() as u64).to_le_bytes());
    for piece in &pieces {
        hasher.update(piece);
    }
    Digest(hasher.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checksum against an independent, sequential evaluation of its definition.
    #[test]
    fn plane_digest_follows_its_definition() {
        let codes: Vec<u8> = (0..CHECKSUM_PIECE * 2 + 5)
            .map(|i| (i * 7 + i / 255) as u8)
            .collect();
        let scales: Vec<u8> = (0..1000).map(|i| (i * 13) as u8).collect();
        let mut text = b"moe-pack planes v1".to_vec();
        text.extend_from_slice(&(codes.len() as u64).to_le_bytes());
        text.extend_from_slice(&(scales.len() as u64).to_le_bytes());
        for piece in [
            &codes[..CHECKSUM_PIECE],
            &codes[CHECKSUM_PIECE..CHECKSUM_PIECE * 2],
            &codes[CHECKSUM_PIECE * 2..],
            &scales[..],
        ] {
            text.extend_from_slice(&Digest::of(piece).0);
        }
        assert_eq!(plane_digest(&codes, &scales), Digest::of(&text));
        // Moving a byte from one plane to the other changes the checksum.
        let (shorter, last) = codes.split_at(codes.len() - 1);
        let mut longer = last.to_vec();
        longer.extend_from_slice(&scales);
        assert_ne!(
            plane_digest(shorter, &longer),
            plane_digest(&codes, &scales)
        );
        // Empty planes are fine.
        let mut empty = b"moe-pack planes v1".to_vec();
        empty.extend_from_slice(&[0; 16]);
        assert_eq!(plane_digest(&[], &[]), Digest::of(&empty));
    }
}
