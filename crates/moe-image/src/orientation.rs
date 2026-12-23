//! The orientation mark of a photo (EXIF tag 0x0112): which way up the camera was held.
//!
//! Only this one number is read. Nothing else of the metadata (place, time, device) is looked
//! at, kept or reported.

use crate::decode::Rgb8;

/// How the stored rows have to be turned to stand upright, as numbered by EXIF (1 to 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Orientation(u8);

impl Orientation {
    /// Stored upright; also for a missing, damaged or unknown mark.
    pub const UPRIGHT: Orientation = Orientation(1);

    /// Reads the mark from the EXIF block of a file.
    pub fn read(exif: &[u8]) -> Orientation {
        let tiff = exif.strip_prefix(b"Exif\0\0").unwrap_or(exif);
        mark(tiff).map_or(Orientation::UPRIGHT, Orientation)
    }

    /// The picture as it is meant to be seen.
    pub fn apply(self, image: Rgb8) -> Rgb8 {
        let (w, h) = (image.width() as usize, image.height() as usize);
        // Source column and row of the pixel at column `x` and row `y` of the result.
        let from: fn(usize, usize, usize, usize) -> (usize, usize) = match self.0 {
            2 => |x, y, w, _| (w - 1 - x, y),
            3 => |x, y, w, h| (w - 1 - x, h - 1 - y),
            4 => |x, y, _, h| (x, h - 1 - y),
            5 => |x, y, _, _| (y, x),
            6 => |x, y, _, h| (y, h - 1 - x),
            7 => |x, y, w, h| (w - 1 - y, h - 1 - x),
            8 => |x, y, w, _| (w - 1 - y, x),
            _ => return image,
        };
        let (cols, rows) = if self.0 >= 5 { (h, w) } else { (w, h) };
        let source = image.data();
        let mut data = Vec::with_capacity(source.len());
        for y in 0..rows {
            for x in 0..cols {
                let (sx, sy) = from(x, y, w, h);
                data.extend_from_slice(&source[(sy * w + sx) * 3..][..3]);
            }
        }
        Rgb8::from_parts(cols as u32, rows as u32, data)
    }
}

/// The value of tag 0x0112 in the first directory of a TIFF block, if it is 1 to 8.
fn mark(tiff: &[u8]) -> Option<u8> {
    let little = match tiff.get(..4)? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let half = |at: usize| -> Option<u16> {
        let bytes = tiff.get(at..at.checked_add(2)?)?.try_into().ok()?;
        Some(if little {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    };
    let word = |at: usize| -> Option<u32> {
        let bytes = tiff.get(at..at.checked_add(4)?)?.try_into().ok()?;
        Some(if little {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    };
    let directory = usize::try_from(word(4)?).ok()?;
    let entries = usize::from(half(directory)?);
    for index in 0..entries {
        // Tag, type, number of values, value: 2 + 2 + 4 + 4 bytes.
        let entry = directory.checked_add(2 + 12 * index)?;
        if half(entry)? == 0x0112 {
            // One 16-bit number, stored in the entry itself.
            let (kind, count) = (half(entry + 2)?, word(entry + 4)?);
            let value = half(entry + 8)?;
            let fits = kind == 3 && count == 1 && (1..=8).contains(&value);
            return fits.then_some(value as u8);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(little: bool, tag: u16, kind: u16, count: u32, value: u16) -> Vec<u8> {
        let half = |v: u16| {
            if little {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            }
        };
        let word = |v: u32| {
            if little {
                v.to_le_bytes()
            } else {
                v.to_be_bytes()
            }
        };
        let mut out = if little { b"II*\0" } else { b"MM\0*" }.to_vec();
        out.extend(word(8));
        out.extend(half(2));
        for (tag, kind, count, value) in [(0x010f, 2, 4, 9), (tag, kind, count, value)] {
            out.extend(half(tag));
            out.extend(half(kind));
            out.extend(word(count));
            out.extend(half(value));
            out.extend([0, 0]);
        }
        out.extend(word(0));
        out
    }

    #[test]
    fn the_mark_is_read_in_both_byte_orders() {
        for little in [true, false] {
            for value in 1..=8 {
                let exif = block(little, 0x0112, 3, 1, value);
                assert_eq!(Orientation::read(&exif), Orientation(value as u8));
                let prefixed = [b"Exif\0\0", exif.as_slice()].concat();
                assert_eq!(Orientation::read(&prefixed), Orientation(value as u8));
            }
        }
    }

    #[test]
    fn anything_else_means_upright() {
        for exif in [
            block(true, 0x0112, 3, 1, 0),
            block(true, 0x0112, 3, 1, 9),
            block(true, 0x0112, 4, 1, 6),
            block(true, 0x0112, 3, 2, 6),
            block(true, 0x0113, 3, 1, 6),
            Vec::new(),
            b"II*\0\xff\xff\xff\xff".to_vec(),
        ] {
            assert_eq!(Orientation::read(&exif), Orientation::UPRIGHT);
        }
        let whole = block(false, 0x0112, 3, 1, 6);
        for cut in 0..whole.len() {
            // The mark ends 10 bytes into the second entry.
            let expected = if cut >= 8 + 2 + 12 + 10 { 6 } else { 1 };
            assert_eq!(Orientation::read(&whole[..cut]), Orientation(expected));
        }
    }

    #[test]
    fn every_way_of_turning() {
        // 1 2 3
        // 4 5 6
        let image = Rgb8::from_parts(3, 2, (1..=6).flat_map(|v| [v; 3]).collect());
        for (value, width, expected) in [
            (1, 3, [1, 2, 3, 4, 5, 6]),
            (2, 3, [3, 2, 1, 6, 5, 4]),
            (3, 3, [6, 5, 4, 3, 2, 1]),
            (4, 3, [4, 5, 6, 1, 2, 3]),
            (5, 2, [1, 4, 2, 5, 3, 6]),
            (6, 2, [4, 1, 5, 2, 6, 3]),
            (7, 2, [6, 3, 5, 2, 4, 1]),
            (8, 2, [3, 6, 2, 5, 1, 4]),
        ] {
            let turned = Orientation(value).apply(image.clone());
            assert_eq!(turned.width(), width, "{value}");
            let seen: Vec<u8> = turned.data().iter().copied().step_by(3).collect();
            assert_eq!(seen, expected, "{value}");
        }
    }
}
