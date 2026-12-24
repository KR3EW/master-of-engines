//! What a server does with the file of a picture before the encoder: time per step and size.
//!
//! ```text
//! prepare <image>...
//! ```

use std::error::Error;
use std::time::Instant;

use moe_image::{Geometry, Limits, decode, preprocess};

fn main() -> Result<(), Box<dyn Error>> {
    let geometry = Geometry {
        patch: 14,
        merge: 2,
        max_side: 1540,
    };
    for name in std::env::args().skip(1) {
        let bytes = std::fs::read(&name)?;
        let start = Instant::now();
        let image = match decode(&bytes, &Limits::default()) {
            Ok(image) => image,
            Err(e) => {
                println!("{name}: {e}");
                continue;
            }
        };
        let decoded = start.elapsed();
        let pixels = preprocess(&image, geometry)?;
        let scaled = start.elapsed();
        let digest = pixels.digest();
        println!(
            "{name}: {} x {}, {} KiB; read as {} x {}, {} x {} tokens = {} places, {} in the \
             prompt; decode {:.0} ms, scale {:.0} ms, digest {:.0} ms ({:02x})",
            image.width(),
            image.height(),
            bytes.len() / 1024,
            pixels.width,
            pixels.height,
            pixels.grid.cols,
            pixels.grid.rows,
            pixels.grid.image_tokens(),
            pixels.grid.tokens(),
            decoded.as_secs_f64() * 1e3,
            (scaled - decoded).as_secs_f64() * 1e3,
            (start.elapsed() - scaled).as_secs_f64() * 1e3,
            digest[0],
        );
    }
    Ok(())
}
