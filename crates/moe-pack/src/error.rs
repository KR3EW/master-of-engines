//! Error types of the crate.

use std::fmt;
use std::path::PathBuf;

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Everything that can go wrong while planning, packing or reading a pack cache.
#[derive(Debug)]
pub enum Error {
    /// An I/O operation failed.
    Io {
        /// File or directory the operation was about.
        path: PathBuf,
        /// The underlying error.
        source: std::io::Error,
    },
    /// The source checkpoint could not be read.
    Source(moe_format::Error),
    /// A recipe is malformed or asks for something a tensor cannot provide.
    Recipe(String),
    /// A codec was called with data it cannot represent (lengths, non-finite values, scales).
    Codec(String),
    /// A cache file was rejected.
    Cache {
        /// The rejected file.
        path: PathBuf,
        /// Why it was rejected.
        kind: CacheError,
    },
    /// A weight file is damaged ([`crate::check`]); a sentence for the user.
    Damaged(String),
}

/// Why a cache file was rejected. Reading never panics on damaged files; it returns one of these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CacheError {
    /// The file does not start with the magic bytes.
    BadMagic,
    /// The file was written by a format version this reader does not know.
    UnsupportedVersion(u32),
    /// The file is shorter than its preamble or header says.
    Truncated {
        /// Length the preamble or header asks for.
        expected: u64,
        /// Actual length of the file.
        actual: u64,
    },
    /// A field of the fixed preamble is inconsistent.
    Preamble(String),
    /// The header JSON does not match the checksum in the preamble.
    HeaderChecksum,
    /// The header JSON cannot be parsed.
    HeaderJson(String),
    /// The tensor table is inconsistent (bounds, alignment, overlap, sizes).
    Table(String),
    /// The cache was built for something else: other recipe, other source files, other codec.
    KeyMismatch {
        /// Which part of the key differs.
        field: &'static str,
        /// What the caller needs.
        expected: String,
        /// What the file contains.
        found: String,
    },
    /// The cache was made from other weights than the files hold now, or nobody can tell.
    Sources(String),
    /// A part of a multi-part cache is inconsistent with the first part.
    Part(String),
    /// The stored bytes of a tensor do not match their checksum.
    DataChecksum {
        /// Name of the damaged tensor.
        tensor: String,
    },
}

impl fmt::Display for CacheError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CacheError::BadMagic => write!(f, "not a pack cache file (magic bytes missing)"),
            CacheError::UnsupportedVersion(version) => {
                write!(f, "unsupported pack cache format version {version}")
            }
            CacheError::Truncated { expected, actual } => write!(
                f,
                "file is truncated: {expected} bytes expected, {actual} present"
            ),
            CacheError::Preamble(message) => write!(f, "invalid preamble: {message}"),
            CacheError::HeaderChecksum => write!(f, "header does not match its checksum"),
            CacheError::HeaderJson(message) => write!(f, "invalid header: {message}"),
            CacheError::Table(message) => write!(f, "invalid tensor table: {message}"),
            CacheError::KeyMismatch {
                field,
                expected,
                found,
            } => write!(
                f,
                "cache was built for a different {field}: expected {expected}, found {found}"
            ),
            CacheError::Sources(message) => write!(f, "not used: {message}"),
            CacheError::Part(message) => write!(f, "inconsistent cache part: {message}"),
            CacheError::DataChecksum { tensor } => {
                write!(f, "data of tensor `{tensor}` does not match its checksum")
            }
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Error::Source(source) => write!(f, "source checkpoint: {source}"),
            Error::Recipe(message) => write!(f, "recipe: {message}"),
            Error::Codec(message) => write!(f, "codec: {message}"),
            Error::Cache { path, kind } => write!(f, "{}: {kind}", path.display()),
            Error::Damaged(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Source(source) => Some(source),
            _ => None,
        }
    }
}

impl From<moe_format::Error> for Error {
    fn from(source: moe_format::Error) -> Self {
        Error::Source(source)
    }
}

impl From<moe_format::FormatError> for Error {
    fn from(source: moe_format::FormatError) -> Self {
        Error::Codec(source.to_string())
    }
}

impl Error {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Error::Io {
            path: path.into(),
            source,
        }
    }

    pub(crate) fn cache(path: impl Into<PathBuf>, kind: CacheError) -> Self {
        Error::Cache {
            path: path.into(),
            kind,
        }
    }

    /// The reason a cache file was rejected, if this is such an error.
    pub fn cache_error(&self) -> Option<&CacheError> {
        match self {
            Error::Cache { kind, .. } => Some(kind),
            _ => None,
        }
    }
}
