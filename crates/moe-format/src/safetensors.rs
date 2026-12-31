//! Strict reader for the safetensors container format.
//!
//! A safetensors file is laid out as
//!
//! ```text
//! [ 8 bytes: N, little-endian u64 ][ N bytes: JSON header, UTF-8 ][ tensor data ]
//! ```
//!
//! The header is one JSON object that maps tensor names to `dtype`, `shape` and `data_offsets`
//! (`[begin, end)`, relative to the first byte after the header). The optional key `__metadata__`
//! holds a string-to-string map.
//!
//! [`SafetensorsFile::open`] maps the file read-only and validates everything the header claims
//! before any tensor can be accessed:
//!
//! - the header length fits into the file and stays below a limit,
//! - the header is a JSON object, padded with spaces only, without unknown per-tensor fields,
//! - no tensor name occurs twice,
//! - every dtype is known and `product(shape) * size(dtype)` equals the byte range,
//! - every byte range lies inside the file,
//! - byte ranges do not overlap and (unless [`ReadOptions::allow_gaps`] is set) cover the data
//!   section completely.
//!
//! Tensor data is never copied: [`SafetensorsFile::data`] returns slices of the mapping.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

use memmap2::Mmap;
use serde::de::{Deserializer as _, MapAccess, Visitor};
use serde::{Deserialize, Serialize, Serializer};

use crate::error::{Error, HeaderError, Result};

/// Name of the reserved header key that carries free-form metadata.
pub const METADATA_KEY: &str = "__metadata__";

/// Default upper limit for the JSON header (100 MiB).
pub const DEFAULT_MAX_HEADER_LEN: u64 = 100 * 1024 * 1024;

/// Element type of a stored tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Dtype {
    /// Boolean, one byte per element.
    Bool,
    /// Unsigned 8-bit integer. Also the container for packed MXFP4 data and E8M0 scales.
    U8,
    /// Signed 8-bit integer.
    I8,
    /// Signed 16-bit integer.
    I16,
    /// Unsigned 16-bit integer.
    U16,
    /// IEEE 754 binary16.
    F16,
    /// bfloat16: the upper 16 bits of an IEEE 754 binary32.
    Bf16,
    /// Signed 32-bit integer.
    I32,
    /// Unsigned 32-bit integer.
    U32,
    /// IEEE 754 binary32.
    F32,
    /// IEEE 754 binary64.
    F64,
    /// Signed 64-bit integer.
    I64,
    /// Unsigned 64-bit integer.
    U64,
}

impl Dtype {
    /// All dtypes this reader accepts.
    pub const ALL: [Dtype; 13] = [
        Dtype::Bool,
        Dtype::U8,
        Dtype::I8,
        Dtype::I16,
        Dtype::U16,
        Dtype::F16,
        Dtype::Bf16,
        Dtype::I32,
        Dtype::U32,
        Dtype::F32,
        Dtype::F64,
        Dtype::I64,
        Dtype::U64,
    ];

    /// Parses the dtype string used in safetensors headers (`"BF16"`, `"F32"`, ...).
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "BOOL" => Dtype::Bool,
            "U8" => Dtype::U8,
            "I8" => Dtype::I8,
            "I16" => Dtype::I16,
            "U16" => Dtype::U16,
            "F16" => Dtype::F16,
            "BF16" => Dtype::Bf16,
            "I32" => Dtype::I32,
            "U32" => Dtype::U32,
            "F32" => Dtype::F32,
            "F64" => Dtype::F64,
            "I64" => Dtype::I64,
            "U64" => Dtype::U64,
            _ => return None,
        })
    }

    /// The dtype string used in safetensors headers.
    pub fn name(self) -> &'static str {
        match self {
            Dtype::Bool => "BOOL",
            Dtype::U8 => "U8",
            Dtype::I8 => "I8",
            Dtype::I16 => "I16",
            Dtype::U16 => "U16",
            Dtype::F16 => "F16",
            Dtype::Bf16 => "BF16",
            Dtype::I32 => "I32",
            Dtype::U32 => "U32",
            Dtype::F32 => "F32",
            Dtype::F64 => "F64",
            Dtype::I64 => "I64",
            Dtype::U64 => "U64",
        }
    }

    /// Size of one element in bytes.
    pub fn size(self) -> usize {
        match self {
            Dtype::Bool | Dtype::U8 | Dtype::I8 => 1,
            Dtype::I16 | Dtype::U16 | Dtype::F16 | Dtype::Bf16 => 2,
            Dtype::I32 | Dtype::U32 | Dtype::F32 => 4,
            Dtype::F64 | Dtype::I64 | Dtype::U64 => 8,
        }
    }
}

impl fmt::Display for Dtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl Serialize for Dtype {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        serializer.serialize_str(self.name())
    }
}

/// One tensor entry of a safetensors header, already validated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name (the JSON key).
    pub name: String,
    /// Element type.
    pub dtype: Dtype,
    /// Shape as stored. An empty shape is a scalar with one element.
    pub shape: Vec<usize>,
    /// First byte of the tensor, relative to the data section.
    pub begin: u64,
    /// One past the last byte of the tensor, relative to the data section.
    pub end: u64,
}

impl TensorInfo {
    /// Number of stored bytes.
    pub fn byte_len(&self) -> u64 {
        self.end - self.begin
    }

    /// Number of stored elements (`byte_len / dtype.size()`).
    pub fn num_elements(&self) -> u64 {
        self.byte_len() / self.dtype.size() as u64
    }
}

/// Options for reading safetensors files.
#[derive(Clone, Debug)]
pub struct ReadOptions {
    /// Largest accepted JSON header in bytes. Defaults to [`DEFAULT_MAX_HEADER_LEN`].
    pub max_header_len: u64,
    /// Accept data bytes that belong to no tensor (holes between tensors or trailing bytes).
    ///
    /// The format forbids them and the default is `false`. Overlapping tensors are rejected in
    /// either case.
    pub allow_gaps: bool,
}

impl Default for ReadOptions {
    fn default() -> Self {
        ReadOptions {
            max_header_len: DEFAULT_MAX_HEADER_LEN,
            allow_gaps: false,
        }
    }
}

/// A parsed and validated safetensors header.
#[derive(Clone, Debug)]
pub struct Header {
    metadata: Option<BTreeMap<String, String>>,
    tensors: Vec<TensorInfo>,
    index: HashMap<String, u32>,
}

impl Header {
    /// The `__metadata__` map, if the header has one.
    pub fn metadata(&self) -> Option<&BTreeMap<String, String>> {
        self.metadata.as_ref()
    }

    /// All tensors in the order of the header.
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Looks a tensor up by name in constant time.
    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i as usize])
    }

    /// Position of a tensor in [`Header::tensors`].
    pub fn position(&self, name: &str) -> Option<usize> {
        self.index.get(name).map(|&i| i as usize)
    }

    /// Number of tensors.
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// `true` if the header lists no tensor.
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTensor<'a> {
    #[serde(borrow)]
    dtype: Cow<'a, str>,
    shape: Vec<u64>,
    data_offsets: (u64, u64),
}

struct RawHeader<'a> {
    metadata: Option<BTreeMap<String, String>>,
    metadata_count: usize,
    tensors: Vec<(String, RawTensor<'a>)>,
}

struct RawHeaderVisitor {
    capacity: usize,
}

impl<'de> Visitor<'de> for RawHeaderVisitor {
    type Value = RawHeader<'de>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a safetensors header object")
    }

    fn visit_map<A: MapAccess<'de>>(
        self,
        mut map: A,
    ) -> std::result::Result<Self::Value, A::Error> {
        use serde::de::Error as _;
        let mut raw = RawHeader {
            metadata: None,
            metadata_count: 0,
            tensors: Vec::with_capacity(self.capacity),
        };
        // Duplicate keys are kept here on purpose and rejected by the caller with a typed error.
        while let Some(key) = map.next_key::<String>()? {
            if key == METADATA_KEY {
                raw.metadata = map
                    .next_value::<Option<BTreeMap<String, String>>>()
                    .map_err(|e| A::Error::custom(format!("{METADATA_KEY}: {e}")))?;
                raw.metadata_count += 1;
            } else {
                let tensor = map
                    .next_value::<RawTensor<'de>>()
                    .map_err(|e| A::Error::custom(format!("tensor {key:?}: {e}")))?;
                raw.tensors.push((key, tensor));
            }
        }
        Ok(raw)
    }
}

/// Parses and validates the JSON header of a safetensors file.
///
/// `json` is the header without the 8-byte length prefix, `data_len` the number of bytes that
/// follow the header in the file. All checks listed in the [module documentation](self) are
/// applied. The function never panics on malformed input.
pub fn parse_header(
    json: &[u8],
    data_len: u64,
    options: &ReadOptions,
) -> std::result::Result<Header, HeaderError> {
    // The format pads the header with spaces (0x20) only.
    let mut end = json.len();
    while end > 0 && json[end - 1] == b' ' {
        end -= 1;
    }
    let json = &json[..end];
    if json.first() != Some(&b'{') || json.last() != Some(&b'}') {
        return Err(HeaderError::NotAnObject);
    }

    let mut deserializer = serde_json::Deserializer::from_slice(json);
    let raw = (&mut deserializer)
        .deserialize_map(RawHeaderVisitor {
            // A typical entry takes 90 to 120 bytes; a rough guess avoids most regrowth.
            capacity: json.len() / 96,
        })
        .map_err(|e| HeaderError::Json(e.to_string()))?;
    deserializer
        .end()
        .map_err(|e| HeaderError::Json(e.to_string()))?;

    if raw.metadata_count > 1 {
        return Err(HeaderError::DuplicateMetadata);
    }
    if raw.tensors.len() > u32::MAX as usize {
        return Err(HeaderError::Json("too many tensors".to_string()));
    }

    let mut tensors = Vec::with_capacity(raw.tensors.len());
    let mut index = HashMap::with_capacity(raw.tensors.len());
    for (position, (name, tensor)) in raw.tensors.into_iter().enumerate() {
        let Some(dtype) = Dtype::from_name(&tensor.dtype) else {
            return Err(HeaderError::UnknownDtype {
                name,
                dtype: tensor.dtype.into_owned(),
            });
        };
        let (begin, end) = tensor.data_offsets;
        if begin > end {
            return Err(HeaderError::InvertedOffsets { name, begin, end });
        }
        let mut shape = Vec::with_capacity(tensor.shape.len());
        for &dim in &tensor.shape {
            match usize::try_from(dim) {
                Ok(dim) => shape.push(dim),
                Err(_) => return Err(HeaderError::ShapeOverflow { name }),
            }
        }
        // A zero dimension makes the tensor empty even if another dimension is huge; only a
        // product that really overflows is an error.
        let elements = if tensor.shape.contains(&0) {
            Some(0)
        } else {
            tensor
                .shape
                .iter()
                .try_fold(1u64, |product, &dim| product.checked_mul(dim))
        };
        let Some(expected) = elements.and_then(|n| n.checked_mul(dtype.size() as u64)) else {
            return Err(HeaderError::ShapeOverflow { name });
        };
        if end > data_len {
            return Err(HeaderError::OutOfBounds {
                name,
                end,
                data_len,
            });
        }
        if end - begin != expected {
            return Err(HeaderError::SizeMismatch {
                name,
                expected,
                actual: end - begin,
            });
        }
        if index.insert(name.clone(), position as u32).is_some() {
            return Err(HeaderError::DuplicateName { name });
        }
        tensors.push(TensorInfo {
            name,
            dtype,
            shape,
            begin,
            end,
        });
    }

    check_coverage(&tensors, data_len, options.allow_gaps)?;

    Ok(Header {
        metadata: raw.metadata,
        tensors,
        index,
    })
}

/// Rejects overlapping tensors and, unless allowed, unused bytes in the data section.
fn check_coverage(
    tensors: &[TensorInfo],
    data_len: u64,
    allow_gaps: bool,
) -> std::result::Result<(), HeaderError> {
    let mut order: Vec<u32> = (0..tensors.len() as u32).collect();
    // Headers written by the usual tools are already in offset order, which makes this cheap.
    order.sort_by_key(|&i| {
        let tensor = &tensors[i as usize];
        (tensor.begin, tensor.end)
    });
    let mut cursor: u64 = 0;
    let mut previous: Option<&TensorInfo> = None;
    for &i in &order {
        let tensor = &tensors[i as usize];
        if tensor.begin < cursor && tensor.begin != tensor.end {
            // `previous` is always set here because the cursor only moves with a tensor.
            let first = previous.map(|p| p.name.clone()).unwrap_or_default();
            return Err(HeaderError::Overlap {
                first,
                second: tensor.name.clone(),
            });
        }
        if tensor.begin > cursor && !allow_gaps {
            return Err(HeaderError::Gap {
                begin: cursor,
                end: tensor.begin,
            });
        }
        if tensor.end > cursor {
            cursor = tensor.end;
            previous = Some(tensor);
        }
    }
    if cursor < data_len && !allow_gaps {
        return Err(HeaderError::Gap {
            begin: cursor,
            end: data_len,
        });
    }
    Ok(())
}

/// A memory-mapped safetensors file with a validated header.
pub struct SafetensorsFile {
    path: PathBuf,
    file: File,
    opened: std::fs::Metadata,
    map: Mmap,
    data_start: usize,
    header: Header,
}

impl fmt::Debug for SafetensorsFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SafetensorsFile")
            .field("path", &self.path)
            .field("file_len", &self.map.len())
            .field("data_start", &self.data_start)
            .field("tensors", &self.header.len())
            .finish()
    }
}

impl SafetensorsFile {
    /// Opens and validates a file with default [`ReadOptions`].
    ///
    /// The file is mapped read-only; nothing but the header is read. The file must not be
    /// truncated or rewritten while the returned value is alive (the usual contract of memory
    /// mapped files: a truncation by another process ends in a bus error on access).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(path, &ReadOptions::default())
    }

    /// Opens and validates a file with explicit options.
    pub fn open_with(path: impl AsRef<Path>, options: &ReadOptions) -> Result<Self> {
        let path = path.as_ref();
        let io_error = |source| Error::Io {
            path: path.to_path_buf(),
            source,
        };
        let header_error = |error| Error::Safetensors {
            path: path.to_path_buf(),
            error,
        };

        let file = File::open(path).map_err(io_error)?;
        let opened = file.metadata().map_err(io_error)?;
        let file_len = opened.len();
        if file_len < 8 {
            return Err(header_error(HeaderError::FileTooSmall { file_len }));
        }
        // SAFETY: The mapping is read-only and private to this value. All offsets handed out
        // later are validated against the mapped length below. The remaining hazard of any file
        // mapping, another process truncating the file while it is mapped, is documented as a
        // caller obligation on `open`.
        let map = unsafe { Mmap::map(&file) }.map_err(io_error)?;
        if (map.len() as u64) < 8 {
            return Err(header_error(HeaderError::FileTooSmall {
                file_len: map.len() as u64,
            }));
        }
        let file_len = map.len() as u64;

        let mut prefix = [0u8; 8];
        prefix.copy_from_slice(&map[..8]);
        let header_len = u64::from_le_bytes(prefix);
        if header_len > options.max_header_len {
            return Err(header_error(HeaderError::HeaderTooLarge {
                header_len,
                max: options.max_header_len,
            }));
        }
        if header_len > file_len - 8 {
            return Err(header_error(HeaderError::HeaderExceedsFile {
                header_len,
                file_len,
            }));
        }
        // `header_len <= file_len - 8 <= usize::MAX`, so these conversions cannot truncate.
        let data_start = 8 + header_len as usize;
        let data_len = file_len - 8 - header_len;
        let header = parse_header(&map[8..data_start], data_len, options).map_err(header_error)?;

        Ok(SafetensorsFile {
            path: path.to_path_buf(),
            file,
            opened,
            map,
            data_start,
            header,
        })
    }

    /// Size and times the mapped file had when it was opened. Another file may have its path now.
    pub fn opened(&self) -> &std::fs::Metadata {
        &self.opened
    }

    /// Reads bytes of the mapped file from `offset` on. A disk that fails is an error here, not a
    /// signal as with the mapping.
    pub fn read_at(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt as _;
            self.file.read_exact_at(buf, offset)
        }
        #[cfg(not(unix))]
        {
            let from = usize::try_from(offset).unwrap_or(usize::MAX);
            let bytes = self.map.get(from..).and_then(|b| b.get(..buf.len()));
            buf.copy_from_slice(bytes.ok_or(std::io::ErrorKind::UnexpectedEof)?);
            Ok(())
        }
    }

    /// Path the file was opened from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Entire mapped file, including the header, for content verification.
    pub fn file_bytes(&self) -> &[u8] {
        &self.map
    }

    /// Brings a range of the file into the page cache with plain reads and maps it, so that a
    /// use of the mapping does not wait for the disk. `buf` is scratch space. Returns the bytes
    /// read: 0 if the range was in memory.
    pub(crate) fn fetch(
        &self,
        range: std::ops::Range<usize>,
        buf: &mut Vec<u8>,
    ) -> std::io::Result<u64> {
        if range.is_empty() || self.resident(&range) {
            return Ok(0);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt as _;
            buf.resize(range.len(), 0);
            self.file.read_exact_at(buf, range.start as u64)?;
        }
        #[cfg(not(unix))]
        let _ = buf;
        // A file system with a cache of its own (ZFS) keeps what was read there; this moves it
        // to where the mapping finds it. Older kernels do not know the call: then the first use
        // does it.
        #[cfg(target_os = "linux")]
        let _ = self
            .map
            .advise_range(memmap2::Advice::PopulateRead, range.start, range.len());
        Ok(range.len() as u64)
    }

    /// Whether all pages of a range are in memory. `false` if that cannot be told.
    #[cfg(target_os = "linux")]
    fn resident(&self, range: &std::ops::Range<usize>) -> bool {
        // SAFETY: `sysconf` has no preconditions.
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let Some(page) = usize::try_from(page).ok().filter(|p| p.is_power_of_two()) else {
            return false;
        };
        let start = range.start & !(page - 1);
        let mut pages = vec![0u8; (range.end - start).div_ceil(page)];
        let Some(bytes) = self.map.get(start..range.end) else {
            return false;
        };
        // SAFETY: the mapping starts at a page, so `bytes` does too and lies inside of it;
        // `pages` has one entry per page of the range. The call only writes to `pages`.
        let rc = unsafe {
            libc::mincore(
                bytes.as_ptr().cast_mut().cast(),
                bytes.len(),
                pages.as_mut_ptr().cast(),
            )
        };
        rc == 0 && pages.iter().all(|p| p & 1 == 1)
    }

    #[cfg(not(target_os = "linux"))]
    fn resident(&self, _: &std::ops::Range<usize>) -> bool {
        false
    }

    /// The validated header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// The `__metadata__` map, if present.
    pub fn metadata(&self) -> Option<&BTreeMap<String, String>> {
        self.header.metadata()
    }

    /// All tensors in the order of the header.
    pub fn tensors(&self) -> &[TensorInfo] {
        self.header.tensors()
    }

    /// Total length of the file in bytes.
    pub fn file_len(&self) -> u64 {
        self.map.len() as u64
    }

    /// Length of the JSON header in bytes (without the 8-byte prefix).
    pub fn header_len(&self) -> u64 {
        self.data_start as u64 - 8
    }

    /// Length of the data section in bytes.
    pub fn data_len(&self) -> u64 {
        (self.map.len() - self.data_start) as u64
    }

    /// The bytes of a tensor listed in this file's header, without copying.
    ///
    /// `info` must come from [`SafetensorsFile::tensors`] or [`Header::get`] of this file. A
    /// foreign `info` whose range does not fit yields an empty slice instead of a panic.
    pub fn data(&self, info: &TensorInfo) -> &[u8] {
        let data = &self.map[self.data_start..];
        // Offsets were validated against the data length when the header was parsed, therefore
        // they fit into `usize`.
        data.get(info.begin as usize..info.end as usize)
            .unwrap_or(&[])
    }

    /// Looks a tensor up by name and returns its description and bytes.
    pub fn tensor(&self, name: &str) -> Option<(&TensorInfo, &[u8])> {
        let info = self.header.get(name)?;
        Some((info, self.data(info)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str, data_len: u64) -> std::result::Result<Header, HeaderError> {
        parse_header(json.as_bytes(), data_len, &ReadOptions::default())
    }

    #[test]
    fn dtype_names_round_trip() {
        for dtype in Dtype::ALL {
            assert_eq!(Dtype::from_name(dtype.name()), Some(dtype));
        }
        assert_eq!(Dtype::from_name("bf16"), None);
        assert_eq!(Dtype::Bf16.size(), 2);
        assert_eq!(Dtype::F64.size(), 8);
    }

    #[test]
    fn accepts_minimal_header() {
        let header = parse(
            r#"{"a":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"b":{"dtype":"U8","shape":[3],"data_offsets":[16,19]},"__metadata__":{"format":"pt"}}   "#,
            19,
        )
        .unwrap();
        assert_eq!(header.len(), 2);
        assert_eq!(header.metadata().unwrap()["format"], "pt");
        let a = header.get("a").unwrap();
        assert_eq!(
            (a.dtype, a.shape.as_slice(), a.begin, a.end),
            (Dtype::F32, &[2, 2][..], 0, 16)
        );
        assert_eq!(a.num_elements(), 4);
        assert_eq!(header.position("b"), Some(1));
        assert!(header.get("c").is_none());
    }

    #[test]
    fn accepts_empty_object_scalars_and_empty_tensors() {
        assert!(parse("{}", 0).unwrap().is_empty());
        let header = parse(
            r#"{"s":{"dtype":"F64","shape":[],"data_offsets":[0,8]},"e":{"dtype":"F32","shape":[0,5],"data_offsets":[8,8]}}"#,
            8,
        )
        .unwrap();
        assert_eq!(header.get("s").unwrap().num_elements(), 1);
        assert_eq!(header.get("e").unwrap().num_elements(), 0);
    }

    #[test]
    fn rejects_non_objects_and_bad_padding() {
        assert_eq!(parse("", 0).unwrap_err(), HeaderError::NotAnObject);
        assert_eq!(parse("[]", 0).unwrap_err(), HeaderError::NotAnObject);
        assert_eq!(parse(" {}", 0).unwrap_err(), HeaderError::NotAnObject);
        assert_eq!(parse("{}\n", 0).unwrap_err(), HeaderError::NotAnObject);
        assert_eq!(parse("{}\0\0", 0).unwrap_err(), HeaderError::NotAnObject);
        assert!(matches!(parse("{]}", 0), Err(HeaderError::Json(_))));
        assert!(matches!(parse("{}{}", 0), Err(HeaderError::Json(_))));
        assert!(matches!(parse("{\"a\":1}", 0), Err(HeaderError::Json(_))));
    }

    #[test]
    fn rejects_invalid_utf8() {
        let mut json = br#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#.to_vec();
        json[2] = 0xFF;
        assert!(matches!(
            parse_header(&json, 1, &ReadOptions::default()),
            Err(HeaderError::Json(_))
        ));
    }

    #[test]
    fn rejects_structural_defects_in_entries() {
        // Missing field.
        let error = parse(r#"{"a":{"dtype":"U8","shape":[1]}}"#, 1).unwrap_err();
        assert!(
            matches!(&error, HeaderError::Json(m) if m.contains("\"a\"") && m.contains("data_offsets"))
        );
        // Unknown field.
        assert!(matches!(
            parse(
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1],"x":1}}"#,
                1
            ),
            Err(HeaderError::Json(_))
        ));
        // Negative, fractional and oversized numbers.
        for shape in ["[-1]", "[1.5]", "[18446744073709551616]", "\"1\"", "[[1]]"] {
            let json = format!(r#"{{"a":{{"dtype":"U8","shape":{shape},"data_offsets":[0,1]}}}}"#);
            assert!(
                matches!(parse(&json, 1), Err(HeaderError::Json(_))),
                "{shape}"
            );
        }
        for offsets in ["[0]", "[0,1,2]", "[-1,0]", "[0,1.0]", "null"] {
            let json = format!(r#"{{"a":{{"dtype":"U8","shape":[1],"data_offsets":{offsets}}}}}"#);
            assert!(
                matches!(parse(&json, 1), Err(HeaderError::Json(_))),
                "{offsets}"
            );
        }
    }

    #[test]
    fn rejects_unknown_dtype() {
        assert_eq!(
            parse(
                r#"{"a":{"dtype":"F128","shape":[1],"data_offsets":[0,16]}}"#,
                16
            )
            .unwrap_err(),
            HeaderError::UnknownDtype {
                name: "a".into(),
                dtype: "F128".into()
            }
        );
    }

    #[test]
    fn rejects_size_mismatch_and_bounds() {
        assert_eq!(
            parse(
                r#"{"a":{"dtype":"BF16","shape":[3],"data_offsets":[0,5]}}"#,
                5
            )
            .unwrap_err(),
            HeaderError::SizeMismatch {
                name: "a".into(),
                expected: 6,
                actual: 5
            }
        );
        assert_eq!(
            parse(
                r#"{"a":{"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}"#,
                5
            )
            .unwrap_err(),
            HeaderError::OutOfBounds {
                name: "a".into(),
                end: 6,
                data_len: 5
            }
        );
        assert_eq!(
            parse(
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[4,3]}}"#,
                5
            )
            .unwrap_err(),
            HeaderError::InvertedOffsets {
                name: "a".into(),
                begin: 4,
                end: 3
            }
        );
    }

    #[test]
    fn rejects_shape_overflow() {
        let error = parse(
            r#"{"a":{"dtype":"F64","shape":[4294967296,4294967296],"data_offsets":[0,8]}}"#,
            8,
        )
        .unwrap_err();
        assert_eq!(error, HeaderError::ShapeOverflow { name: "a".into() });
        // The element count fits, the byte count does not.
        let error = parse(
            r#"{"a":{"dtype":"F64","shape":[4611686018427387904],"data_offsets":[0,8]}}"#,
            8,
        )
        .unwrap_err();
        assert_eq!(error, HeaderError::ShapeOverflow { name: "a".into() });
        // A zero dimension next to a huge one is an empty tensor, not an overflow.
        assert!(
            parse(
                r#"{"a":{"dtype":"F64","shape":[0,4294967296,4294967296],"data_offsets":[0,0]}}"#,
                0
            )
            .is_ok()
        );
    }

    #[test]
    fn rejects_duplicates() {
        assert_eq!(
            parse(
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"a":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
                2
            )
            .unwrap_err(),
            HeaderError::DuplicateName { name: "a".into() }
        );
        // The same name written with an escape is still the same name.
        assert_eq!(
            parse(
                r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"\u0061":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#,
                2
            )
            .unwrap_err(),
            HeaderError::DuplicateName { name: "a".into() }
        );
        assert_eq!(
            parse(r#"{"__metadata__":{},"__metadata__":{}}"#, 0).unwrap_err(),
            HeaderError::DuplicateMetadata
        );
    }

    #[test]
    fn rejects_bad_metadata() {
        assert!(matches!(
            parse(r#"{"__metadata__":{"a":1}}"#, 0),
            Err(HeaderError::Json(m)) if m.contains("__metadata__")
        ));
        assert!(matches!(
            parse(r#"{"__metadata__":[]}"#, 0),
            Err(HeaderError::Json(_))
        ));
        assert!(
            parse(r#"{"__metadata__":null}"#, 0)
                .unwrap()
                .metadata()
                .is_none()
        );
    }

    #[test]
    fn rejects_overlap_gap_and_trailing_bytes() {
        let overlap = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[3,7]}}"#;
        assert_eq!(
            parse(overlap, 7).unwrap_err(),
            HeaderError::Overlap {
                first: "a".into(),
                second: "b".into()
            }
        );
        // Same range twice.
        let same = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        assert!(matches!(parse(same, 4), Err(HeaderError::Overlap { .. })));
        // One tensor nested inside another, listed in reverse order.
        let nested = r#"{"b":{"dtype":"U8","shape":[1],"data_offsets":[2,3]},"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}"#;
        assert_eq!(
            parse(nested, 8).unwrap_err(),
            HeaderError::Overlap {
                first: "a".into(),
                second: "b".into()
            }
        );

        let gap = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[5,9]}}"#;
        assert_eq!(
            parse(gap, 9).unwrap_err(),
            HeaderError::Gap { begin: 4, end: 5 }
        );
        let leading = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[1,5]}}"#;
        assert_eq!(
            parse(leading, 5).unwrap_err(),
            HeaderError::Gap { begin: 0, end: 1 }
        );
        let trailing = r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        assert_eq!(
            parse(trailing, 6).unwrap_err(),
            HeaderError::Gap { begin: 4, end: 6 }
        );
        assert_eq!(
            parse("{}", 1).unwrap_err(),
            HeaderError::Gap { begin: 0, end: 1 }
        );

        let lenient = ReadOptions {
            allow_gaps: true,
            ..ReadOptions::default()
        };
        assert!(parse_header(gap.as_bytes(), 9, &lenient).is_ok());
        assert!(parse_header(trailing.as_bytes(), 6, &lenient).is_ok());
        // Overlaps stay forbidden.
        assert!(parse_header(overlap.as_bytes(), 7, &lenient).is_err());
    }

    /// Random byte edits of a valid header: the parser must return, and whatever it accepts must
    /// satisfy the documented guarantees.
    #[test]
    fn mutated_headers_never_panic_and_accepted_ones_are_consistent() {
        let good = br#"{"__metadata__":{"format":"pt"},"layers.0.w.weight":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]},"layers.0.w.qscale_weight":{"dtype":"F32","shape":[2,1],"data_offsets":[12,20]},"e.weight":{"dtype":"U8","shape":[1,16],"data_offsets":[20,36]},"e.weight_scale":{"dtype":"U8","shape":[1,1],"data_offsets":[36,37]}}"#;
        assert!(parse_header(good, 37, &ReadOptions::default()).is_ok());
        let replacements = b"0123456789[]{}:,\"\\ -.eEnulltrue\0\xff";
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (state >> 33) as usize
        };
        let mut accepted = 0;
        for round in 0..30_000 {
            let mut bytes = good.to_vec();
            for _ in 0..1 + round % 4 {
                let position = next() % bytes.len();
                match next() % 3 {
                    0 => bytes[position] = replacements[next() % replacements.len()],
                    1 => {
                        bytes.remove(position);
                    }
                    _ => bytes.insert(position, replacements[next() % replacements.len()]),
                }
            }
            for allow_gaps in [false, true] {
                let options = ReadOptions {
                    allow_gaps,
                    ..ReadOptions::default()
                };
                let Ok(header) = parse_header(&bytes, 37, &options) else {
                    continue;
                };
                accepted += 1;
                let mut covered = [0u8; 37];
                for tensor in header.tensors() {
                    assert!(tensor.begin <= tensor.end && tensor.end <= 37);
                    let elements: u64 = tensor.shape.iter().map(|&d| d as u64).product();
                    assert_eq!(tensor.byte_len(), elements * tensor.dtype.size() as u64);
                    for slot in &mut covered[tensor.begin as usize..tensor.end as usize] {
                        *slot += 1;
                    }
                    assert_eq!(header.get(&tensor.name), Some(tensor));
                }
                assert!(covered.iter().all(|&count| count <= 1), "overlap accepted");
                if !allow_gaps {
                    assert!(covered.iter().all(|&count| count == 1), "gap accepted");
                }
            }
        }
        // Some edits only touch a name or the metadata and are legitimately accepted.
        assert!(accepted > 0);
    }

    #[test]
    fn accepts_tensors_in_any_header_order() {
        let json = r#"{"b":{"dtype":"U8","shape":[4],"data_offsets":[4,8]},"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"z":{"dtype":"U8","shape":[0],"data_offsets":[2,2]}}"#;
        let header = parse(json, 8).unwrap();
        assert_eq!(header.tensors()[0].name, "b");
        assert_eq!(header.tensors()[1].name, "a");
    }

    #[test]
    fn wrongly_typed_entries_are_json_errors() {
        let mut json = String::from("{\"a\":");
        json.push_str(&"[".repeat(100_000));
        json.push_str(&"]".repeat(100_000));
        json.push('}');
        assert!(matches!(parse(&json, 0), Err(HeaderError::Json(_))));
        // Deep nesting inside a place where any JSON is skipped must not overflow the stack.
        let mut json =
            String::from("{\"a\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1],\"x\":");
        json.push_str(&"[".repeat(100_000));
        json.push_str(&"]".repeat(100_000));
        json.push_str("}}");
        assert!(matches!(parse(&json, 1), Err(HeaderError::Json(_))));
    }
}
