//! Error types of the crate.
//!
//! Every reader in this crate rejects malformed input with one of these errors. No input file can
//! make the readers panic.

use std::fmt;
use std::io;
use std::path::PathBuf;

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Top-level error of the crate.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// An operating system error while opening, reading or mapping a file.
    Io {
        /// File or directory the operation was applied to.
        path: PathBuf,
        /// Underlying error.
        source: io::Error,
    },
    /// A safetensors file is malformed.
    Safetensors {
        /// The offending file.
        path: PathBuf,
        /// What is wrong with it.
        error: HeaderError,
    },
    /// `params.json` is missing a field, has a field of the wrong type or is inconsistent.
    Params {
        /// The offending file (empty when parsed from memory).
        path: PathBuf,
        /// Human readable reason.
        message: String,
    },
    /// The same tensor name occurs in two files of one catalog.
    DuplicateTensor {
        /// Tensor name.
        name: String,
        /// File that defined the name first.
        first: PathBuf,
        /// File that defined it again.
        second: PathBuf,
    },
    /// A tensor was requested that the catalog does not contain.
    TensorNotFound {
        /// Requested name.
        name: String,
    },
    /// A checkpoint directory does not look as expected (no weight files, missing shard, ...).
    Layout {
        /// Directory or file concerned.
        path: PathBuf,
        /// Human readable reason.
        message: String,
    },
    /// A tensor and its scale tensor do not fit together, or the stored format cannot be decoded.
    Weight {
        /// Name of the weight tensor.
        name: String,
        /// Human readable reason.
        message: String,
    },
    /// A buffer passed to a number format routine has the wrong size.
    Format(FormatError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Safetensors { path, error } => {
                write!(f, "{}: invalid safetensors file: {error}", path.display())
            }
            Error::Params { path, message } => {
                if path.as_os_str().is_empty() {
                    write!(f, "invalid params.json: {message}")
                } else {
                    write!(f, "{}: invalid params.json: {message}", path.display())
                }
            }
            Error::DuplicateTensor {
                name,
                first,
                second,
            } => write!(
                f,
                "tensor {name:?} is defined twice, in {} and in {}",
                first.display(),
                second.display()
            ),
            Error::TensorNotFound { name } => write!(f, "tensor {name:?} not found"),
            Error::Layout { path, message } => write!(f, "{}: {message}", path.display()),
            Error::Weight { name, message } => write!(f, "weight {name:?}: {message}"),
            Error::Format(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Safetensors { error, .. } => Some(error),
            Error::Format(error) => Some(error),
            _ => None,
        }
    }
}

impl From<FormatError> for Error {
    fn from(error: FormatError) -> Self {
        Error::Format(error)
    }
}

/// Reasons why a safetensors file is rejected.
///
/// Offsets in these errors are relative to the start of the data section (the byte after the JSON
/// header), exactly as they are written in the header.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum HeaderError {
    /// The file is shorter than the 8-byte length prefix.
    FileTooSmall {
        /// Actual file length in bytes.
        file_len: u64,
    },
    /// The declared header length exceeds the configured limit.
    HeaderTooLarge {
        /// Declared header length.
        header_len: u64,
        /// Configured limit.
        max: u64,
    },
    /// The declared header length reaches beyond the end of the file.
    HeaderExceedsFile {
        /// Declared header length.
        header_len: u64,
        /// Actual file length in bytes.
        file_len: u64,
    },
    /// The header does not start with `{` or does not end with `}` (plus optional space padding).
    NotAnObject,
    /// The header is not valid JSON of the expected structure.
    Json(String),
    /// The header contains more than one `__metadata__` entry.
    DuplicateMetadata,
    /// A tensor name occurs twice in one header.
    DuplicateName {
        /// The repeated name.
        name: String,
    },
    /// A tensor uses a dtype this reader does not know.
    UnknownDtype {
        /// Tensor name.
        name: String,
        /// The dtype string from the header.
        dtype: String,
    },
    /// The product of the shape (times the element size) does not fit into 64 bits.
    ShapeOverflow {
        /// Tensor name.
        name: String,
    },
    /// `data_offsets` has its begin after its end.
    InvertedOffsets {
        /// Tensor name.
        name: String,
        /// Begin offset.
        begin: u64,
        /// End offset.
        end: u64,
    },
    /// The byte range of a tensor reaches beyond the end of the file.
    OutOfBounds {
        /// Tensor name.
        name: String,
        /// End offset of the tensor.
        end: u64,
        /// Length of the data section of the file.
        data_len: u64,
    },
    /// The byte range does not match dtype and shape.
    SizeMismatch {
        /// Tensor name.
        name: String,
        /// Bytes required by dtype and shape.
        expected: u64,
        /// Bytes covered by `data_offsets`.
        actual: u64,
    },
    /// Two tensors share bytes.
    Overlap {
        /// Tensor that starts first.
        first: String,
        /// Tensor that starts inside the first one.
        second: String,
    },
    /// There are bytes in the data section that belong to no tensor.
    Gap {
        /// Offset where the unused bytes start.
        begin: u64,
        /// Offset where the next tensor (or the end of the file) follows.
        end: u64,
    },
}

impl fmt::Display for HeaderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HeaderError::FileTooSmall { file_len } => write!(
                f,
                "file has {file_len} bytes, too small for the 8-byte header length"
            ),
            HeaderError::HeaderTooLarge { header_len, max } => write!(
                f,
                "declared header length {header_len} exceeds the limit of {max} bytes"
            ),
            HeaderError::HeaderExceedsFile {
                header_len,
                file_len,
            } => write!(
                f,
                "declared header length {header_len} does not fit into the file of {file_len} bytes"
            ),
            HeaderError::NotAnObject => write!(
                f,
                "header must be a JSON object starting with '{{', padded with spaces only"
            ),
            HeaderError::Json(message) => write!(f, "header JSON: {message}"),
            HeaderError::DuplicateMetadata => write!(f, "header has more than one __metadata__"),
            HeaderError::DuplicateName { name } => {
                write!(f, "tensor {name:?} is listed twice in the header")
            }
            HeaderError::UnknownDtype { name, dtype } => {
                write!(f, "tensor {name:?} has unknown dtype {dtype:?}")
            }
            HeaderError::ShapeOverflow { name } => {
                write!(f, "tensor {name:?}: shape is too large (size overflows)")
            }
            HeaderError::InvertedOffsets { name, begin, end } => write!(
                f,
                "tensor {name:?}: data_offsets begin {begin} is after end {end}"
            ),
            HeaderError::OutOfBounds {
                name,
                end,
                data_len,
            } => write!(
                f,
                "tensor {name:?} ends at data byte {end} but the file holds only {data_len} data \
                 bytes (file truncated or download incomplete?)"
            ),
            HeaderError::SizeMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "tensor {name:?}: dtype and shape need {expected} bytes but data_offsets cover \
                 {actual}"
            ),
            HeaderError::Overlap { first, second } => {
                write!(f, "tensors {first:?} and {second:?} overlap")
            }
            HeaderError::Gap { begin, end } => write!(
                f,
                "data bytes {begin}..{end} belong to no tensor (gaps and trailing data are not \
                 allowed)"
            ),
        }
    }
}

impl std::error::Error for HeaderError {}

/// A buffer passed to a number format routine has the wrong size or content.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormatError {
    /// Input and output lengths do not fit together.
    LengthMismatch {
        /// Which buffer is wrong.
        what: &'static str,
        /// Length required by the other arguments.
        expected: usize,
        /// Length that was passed.
        actual: usize,
    },
    /// A block scale is not usable (not a power of two, zero, not finite or out of range).
    InvalidScale {
        /// Index of the block.
        block: usize,
    },
    /// A value cannot be represented (NaN in a format without NaN).
    NotRepresentable {
        /// Index of the element.
        index: usize,
    },
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::LengthMismatch {
                what,
                expected,
                actual,
            } => write!(f, "{what}: expected length {expected}, got {actual}"),
            FormatError::InvalidScale { block } => write!(
                f,
                "scale of block {block} is not a finite power of two in the E8M0 range"
            ),
            FormatError::NotRepresentable { index } => {
                write!(f, "element {index} is NaN and has no code in this format")
            }
        }
    }
}

impl std::error::Error for FormatError {}
