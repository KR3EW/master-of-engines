//! From the bytes of an image file to the input of an image encoder.
//!
//! 1. [`decode`]: PNG, JPEG or WebP to 8-bit RGB, within [`Limits`] that are checked on the
//!    header before anything is allocated. Transparent pixels are put on white, and a photo
//!    with an orientation mark is turned upright. The vendor's preprocessing ignores that
//!    mark; files without one give the same pixels as there.
//! 2. [`Geometry::grid`]: how many image tokens a picture of a given size becomes.
//! 3. [`preprocess`]: resize to that grid and normalise ([`Pixels`]).
//! 4. [`Pixels::digest`]: SHA-256 of exactly what the encoder will see, with its size. Two
//!    pictures may share encoder results or conversation state only if their digests are equal.
//!
//! The resize follows the vendor's preprocessing to the last sample position: which source
//! samples enter a target pixel depends on the rounding of `f64` expressions, and a formula
//! that is equal on paper picks a neighbouring column at some sizes (640 to 644 pixels is one).
#![forbid(unsafe_code)]

mod decode;
mod error;
mod orientation;
mod resize;
#[doc(hidden)]
pub mod testing;

pub use decode::{Format, Limits, Rgb8, decode};
pub use error::{Error, Result};

use sha2::{Digest, Sha256};

/// Mean of the training data per colour channel (R, G, B), for values in `0..=1`.
#[allow(clippy::excessive_precision)] // The published numbers.
pub const MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
/// Standard deviation of the training data per colour channel.
#[allow(clippy::excessive_precision)] // The published numbers.
pub const STD: [f32; 3] = [0.268_629_54, 0.261_302_58, 0.275_777_11];

/// The sizes that decide how a picture is cut into tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    /// Side of a patch in pixels.
    pub patch: u32,
    /// Patches merged into one token along each axis.
    pub merge: u32,
    /// Longest side in pixels; larger pictures are scaled down to it.
    pub max_side: u32,
}

/// Image tokens per row and number of rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Grid {
    /// Tokens per row.
    pub cols: u32,
    /// Rows.
    pub rows: u32,
}

impl Grid {
    /// Tokens that stand for a piece of the picture.
    pub fn image_tokens(self) -> usize {
        self.cols as usize * self.rows as usize
    }

    /// All tokens, with the one that ends every row.
    pub fn tokens(self) -> usize {
        (self.cols as usize + 1) * self.rows as usize
    }
}

impl Geometry {
    /// Side of the square one token covers, in pixels.
    pub fn cell(self) -> u32 {
        self.patch * self.merge
    }

    /// The grid of a picture of `width` x `height` pixels.
    ///
    /// # Errors
    /// If a side of the picture or a size of the geometry is zero, or the cell does not fit
    /// into the longest side.
    pub fn grid(self, width: u32, height: u32) -> Result<Grid> {
        if width == 0 || height == 0 {
            return Err(Error::Empty);
        }
        let cell = self.patch.checked_mul(self.merge).unwrap_or(0);
        if cell == 0 || self.max_side < cell || self.max_side > 1 << 14 {
            return Err(Error::Geometry);
        }
        let side = f64::from(self.max_side);
        let ratio = (f64::from(height) / side).max(f64::from(width) / side);
        let fit = |n: u32| {
            if ratio > 1.0 {
                // Half goes to the even number; a very thin picture keeps one pixel.
                ((f64::from(n) / ratio).round_ties_even() as u32).max(1)
            } else {
                n
            }
        };
        Ok(Grid {
            cols: (fit(width) - 1) / cell + 1,
            rows: (fit(height) - 1) / cell + 1,
        })
    }
}

/// A picture as an image encoder reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct Pixels {
    /// Its grid of image tokens.
    pub grid: Grid,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Normalised values, `[channel, row, column]`.
    pub data: Vec<f32>,
}

impl Pixels {
    /// SHA-256 over the size and every value.
    pub fn digest(&self) -> [u8; 32] {
        let mut hash = Sha256::new();
        hash.update(b"moe-image/1");
        for n in [self.width, self.height, self.grid.cols, self.grid.rows] {
            hash.update(n.to_le_bytes());
        }
        let mut block = [0u8; 4096];
        for values in self.data.chunks(block.len() / 4) {
            let bytes = &mut block[..values.len() * 4];
            for (out, value) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                *out = value.to_le_bytes();
            }
            hash.update(bytes);
        }
        hash.finalize().into()
    }
}

/// Resizes a picture to its grid and normalises it.
///
/// The picture is stretched to whole tokens on both axes; nothing is cut off or padded.
///
/// # Errors
/// As [`Geometry::grid`].
pub fn preprocess(image: &Rgb8, geometry: Geometry) -> Result<Pixels> {
    let grid = geometry.grid(image.width(), image.height())?;
    let (width, height) = (grid.cols * geometry.cell(), grid.rows * geometry.cell());
    let mut data = resize::planes(image, width as usize, height as usize);
    let plane = width as usize * height as usize;
    for (channel, values) in data.chunks_exact_mut(plane).enumerate() {
        for value in values {
            *value = (*value / 255.0 - MEAN[channel]) / STD[channel];
        }
    }
    Ok(Pixels {
        grid,
        width,
        height,
        data,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const NANO: Geometry = Geometry {
        patch: 14,
        merge: 2,
        max_side: 1540,
    };

    #[test]
    fn grids() {
        let grid = |w, h| {
            NANO.grid(w, h)
                .map(|g| (g.cols, g.rows, g.tokens()))
                .unwrap()
        };
        assert_eq!(grid(1, 1), (1, 1, 2));
        assert_eq!(grid(28, 29), (1, 2, 4));
        assert_eq!(grid(1540, 1540), (55, 55, 3080));
        assert_eq!(grid(u32::MAX, u32::MAX), (55, 55, 3080));
        assert_eq!(grid(u32::MAX, 1), (55, 1, 56));
        // 57 / 2 = 28.5 goes to 28, one cell.
        assert_eq!(grid(3080, 57), (55, 1, 56));
        assert!(NANO.grid(0, 5).is_err());
        assert!(Geometry { patch: 0, ..NANO }.grid(5, 5).is_err());
        assert!(
            Geometry {
                patch: u32::MAX,
                ..NANO
            }
            .grid(5, 5)
            .is_err()
        );
    }

    #[test]
    fn the_digest_knows_the_size_and_every_value() {
        let make = |w: u32, h: u32| {
            let data = vec![200; (w * h * 3) as usize];
            preprocess(&Rgb8::new(w, h, data).unwrap(), NANO).unwrap()
        };
        let (wide, tall) = (make(56, 28), make(28, 56));
        // The same values in the same number: only the size differs.
        assert_eq!(wide.data, tall.data);
        assert_ne!(wide.digest(), tall.digest());
        assert_eq!(wide.digest(), make(56, 28).digest());
        let mut other = wide.clone();
        *other.data.last_mut().unwrap() += 1e-6;
        assert_ne!(wide.digest(), other.digest());
    }
}
