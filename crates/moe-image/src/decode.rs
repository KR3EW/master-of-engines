//! Bounded decoding to 8-bit RGB.

use std::io::Cursor;

use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;

use crate::error::{Error, Result};
use crate::orientation::Orientation;

/// What a file may ask for. Checked against the header, before the pixels are allocated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Largest file in bytes.
    pub max_file_bytes: usize,
    /// Largest number of pixels.
    pub max_pixels: u64,
    /// Longest side in pixels.
    pub max_side: u32,
}

impl Default for Limits {
    /// 40 MiB, 50 million pixels, 16,384 pixels on a side. A photo of a current phone camera (48
    /// megapixels) fits, and one of 24 megapixels also as a PNG, which some clients make of the
    /// phone's own format. Decoding holds at most a few hundred megabytes.
    fn default() -> Self {
        Limits {
            max_file_bytes: 40 << 20,
            max_pixels: 50_000_000,
            max_side: 16_384,
        }
    }
}

/// Scans a progressive JPEG file may have. Every scan passes over the whole picture, so their
/// number, not the file size, bounds the time.
const MAX_JPEG_SCANS: usize = 64;

/// The file formats [`decode`] knows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Portable Network Graphics.
    Png,
    /// JPEG, baseline and progressive.
    Jpeg,
    /// WebP, lossy and lossless, without animation.
    WebP,
}

impl Format {
    /// The format by the first bytes of a file; what the sender calls it does not count.
    pub fn of(bytes: &[u8]) -> Option<Format> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some(Format::Png)
        } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
            Some(Format::Jpeg)
        } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
            Some(Format::WebP)
        } else {
            None
        }
    }
}

/// A picture with three bytes per pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rgb8 {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl Rgb8 {
    /// Wraps the pixels of a picture, row after row.
    ///
    /// # Errors
    /// If a side is zero or `data` does not hold `3 * width * height` bytes.
    pub fn new(width: u32, height: u32, data: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::Empty);
        }
        if data.len() as u128 != 3 * u128::from(width) * u128::from(height) {
            return Err(Error::Damaged("wrong number of pixels".to_owned()));
        }
        Ok(Rgb8 {
            width,
            height,
            data,
        })
    }

    /// [`Rgb8::new`] for sizes and data known to fit.
    pub(crate) fn from_parts(width: u32, height: u32, data: Vec<u8>) -> Self {
        debug_assert_eq!(data.len(), 3 * width as usize * height as usize);
        Rgb8 {
            width,
            height,
            data,
        }
    }

    /// Width in pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// `R, G, B` of every pixel, row after row.
    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

/// Decodes an image file.
///
/// Transparent pixels are put on white. Of a file with 16 bits per channel the upper eight
/// count. The EXIF orientation mark is applied, so that a photo taken with the phone upright
/// stands upright (the vendor's preprocessing leaves it lying); it is the only part of the
/// metadata that is read. In a PNG file it counts if it comes before the pixels. Colour
/// profiles are not applied.
///
/// # Errors
/// If the file is not one of the known formats, exceeds `limits`, or is damaged.
pub fn decode(bytes: &[u8], limits: &Limits) -> Result<Rgb8> {
    if bytes.len() > limits.max_file_bytes {
        return Err(Error::FileTooLarge {
            bytes: bytes.len(),
            limit: limits.max_file_bytes,
        });
    }
    match Format::of(bytes).ok_or(Error::UnknownFormat)? {
        Format::Png => png(bytes, limits),
        Format::Jpeg => jpeg(bytes, limits),
        Format::WebP => webp(bytes, limits),
    }
}

/// The number of pixels, if the limits allow it.
fn admit(width: u32, height: u32, limits: &Limits) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(Error::Empty);
    }
    let pixels = u64::from(width) * u64::from(height);
    if pixels > limits.max_pixels || width.max(height) > limits.max_side {
        return Err(Error::TooManyPixels { width, height });
    }
    usize::try_from(pixels).map_err(|_| Error::TooManyPixels { width, height })
}

fn damaged(error: impl std::fmt::Display) -> Error {
    Error::Damaged(error.to_string())
}

/// `value` with coverage `alpha` on white, rounded to nearest.
fn on_white(value: u8, alpha: u8) -> u8 {
    let (value, alpha) = (u32::from(value), u32::from(alpha));
    ((value * alpha + 255 * (255 - alpha) + 127) / 255) as u8
}

fn rgb_from_rgba(data: &[u8]) -> Vec<u8> {
    let pixels = data.as_chunks::<4>().0;
    pixels
        .iter()
        .flat_map(|&[r, g, b, a]| [on_white(r, a), on_white(g, a), on_white(b, a)])
        .collect()
}

fn png(bytes: &[u8], limits: &Limits) -> Result<Rgb8> {
    let budget = usize::try_from(limits.max_pixels.saturating_mul(8)).unwrap_or(usize::MAX);
    let mut decoder =
        png::Decoder::new_with_limits(Cursor::new(bytes), png::Limits { bytes: budget });
    decoder.set_ignore_text_chunk(true);
    decoder.set_ignore_iccp_chunk(true);
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(damaged)?;
    let (width, height) = (reader.info().width, reader.info().height);
    let source = reader.info().color_type;
    let exif = reader.info().exif_metadata.as_deref();
    let orientation = exif.map_or(Orientation::UPRIGHT, Orientation::read);
    let pixels = admit(width, height, limits)?;
    let size = reader
        .output_buffer_size()
        .filter(|&n| n <= pixels * 4)
        .ok_or_else(|| damaged("unexpected size"))?;
    let mut data = vec![0; size];
    let frame = reader.next_frame(&mut data).map_err(damaged)?;
    data.truncate(frame.buffer_size());
    let data = match frame.color_type {
        png::ColorType::Rgb => data,
        // A single transparent colour in an RGB file is ignored by the vendor's preprocessing.
        png::ColorType::Rgba if source == png::ColorType::Rgb => {
            let pixels = data.as_chunks::<4>().0;
            pixels.iter().flat_map(|&[r, g, b, _]| [r, g, b]).collect()
        }
        png::ColorType::Rgba => rgb_from_rgba(&data),
        png::ColorType::Grayscale => data.iter().flat_map(|&v| [v; 3]).collect(),
        png::ColorType::GrayscaleAlpha => {
            let pixels = data.as_chunks::<2>().0;
            pixels
                .iter()
                .flat_map(|&[v, a]| [on_white(v, a); 3])
                .collect()
        }
        png::ColorType::Indexed => return Err(damaged("palette left unexpanded")),
    };
    Ok(orientation.apply(Rgb8::new(width, height, data)?))
}

fn jpeg(bytes: &[u8], limits: &Limits) -> Result<Rgb8> {
    let options = DecoderOptions::default()
        .set_max_width(limits.max_side as usize)
        .set_max_height(limits.max_side as usize)
        .set_use_unsafe(false)
        .set_strict_mode(false)
        .jpeg_set_max_scans(MAX_JPEG_SCANS)
        .jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(damaged)?;
    let (width, height) = decoder.dimensions().ok_or_else(|| damaged("no size"))?;
    let side = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let (width, height) = (side(width), side(height));
    admit(width, height, limits)?;
    if matches!(
        decoder.input_colorspace(),
        Some(ColorSpace::CMYK | ColorSpace::YCCK)
    ) {
        return Err(Error::Unsupported("a JPEG file in print colours (CMYK)"));
    }
    let exif = decoder.exif().map(Vec::as_slice);
    let orientation = exif.map_or(Orientation::UPRIGHT, Orientation::read);
    let data = decoder.decode().map_err(damaged)?;
    Ok(orientation.apply(Rgb8::new(width, height, data)?))
}

fn webp(bytes: &[u8], limits: &Limits) -> Result<Rgb8> {
    let mut decoder = image_webp::WebPDecoder::new(Cursor::new(bytes)).map_err(damaged)?;
    let (width, height) = decoder.dimensions();
    let pixels = admit(width, height, limits)?;
    if decoder.is_animated() {
        return Err(Error::Unsupported("an animated WebP file"));
    }
    decoder.set_memory_limit(usize::try_from(limits.max_pixels * 4).unwrap_or(usize::MAX));
    let channels = if decoder.has_alpha() { 4 } else { 3 };
    let mut data = vec![0; pixels * channels];
    decoder.read_image(&mut data).map_err(damaged)?;
    if channels == 4 {
        data = rgb_from_rgba(&data);
    }
    // A damaged metadata block is no reason to refuse the picture.
    let exif = decoder.exif_metadata().ok().flatten();
    let orientation = exif.map_or(Orientation::UPRIGHT, |exif| Orientation::read(&exif));
    Ok(orientation.apply(Rgb8::new(width, height, data)?))
}
