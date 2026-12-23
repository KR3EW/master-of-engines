//! Errors of image input. Every message is safe to show to the sender of the image.

use std::fmt;

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Why an image was not accepted.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// The first bytes are not those of a PNG, JPEG or WebP file.
    UnknownFormat,
    /// The file is larger than [`crate::Limits::max_file_bytes`].
    FileTooLarge {
        /// Bytes of the file.
        bytes: usize,
        /// The limit.
        limit: usize,
    },
    /// The picture has more pixels or a longer side than allowed.
    TooManyPixels {
        /// Width in pixels.
        width: u32,
        /// Height in pixels.
        height: u32,
    },
    /// A side of the picture is zero.
    Empty,
    /// A valid file with a feature that is not supported (an animation, for example).
    Unsupported(&'static str),
    /// The file is damaged.
    Damaged(String),
    /// The sizes of the encoder make no sense.
    Geometry,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::UnknownFormat => write!(f, "the image is not a PNG, JPEG or WebP file"),
            Error::FileTooLarge { bytes, limit } => {
                write!(f, "the image file has {bytes} bytes, the limit is {limit}")
            }
            Error::TooManyPixels { width, height } => {
                write!(f, "the image has too many pixels ({width} x {height})")
            }
            Error::Empty => write!(f, "the image has no pixels"),
            Error::Unsupported(what) => write!(f, "{what} is not supported"),
            Error::Damaged(why) => write!(f, "the image file is damaged: {why}"),
            Error::Geometry => write!(f, "invalid patch, merge or image size of the encoder"),
        }
    }
}

impl std::error::Error for Error {}
