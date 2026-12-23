//! The picture of the golden values, for the tests of this and other crates.

use crate::Rgb8;

/// Gradients, edges and a little noise, computed in whole numbers.
///
/// # Panics
/// If a side is zero.
pub fn picture(width: u32, height: u32) -> Rgb8 {
    let mut data = Vec::with_capacity(3 * width as usize * height as usize);
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                let smooth = (x * (3 + c) + y * (5 - c) + 40 * c) / 8 % 256;
                let edges = if (x / 37 + y / 23 + c) % 5 == 0 {
                    90
                } else {
                    0
                };
                let mixed = x
                    .wrapping_mul(7919)
                    .wrapping_add(y.wrapping_mul(104_729))
                    .wrapping_add(c * 1_299_709);
                let noise = (mixed ^ (x.wrapping_mul(y) >> 3)) % 17;
                data.push(((smooth + edges + noise) % 256) as u8);
            }
        }
    }
    Rgb8::new(width, height, data).expect("a picture with pixels")
}
