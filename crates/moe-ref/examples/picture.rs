//! Computes the input vectors of a picture with the reference and writes them as raw `f32`.
//!
//! ```text
//! picture <model directory> <image file, or WxH for the test picture> <output file>
//! ```
//!
//! Only `params.json` and the tensors of the image branch are read.

use std::error::Error;
use std::time::Instant;

use moe_format::MistralCheckpoint;
use moe_image::{Geometry, Limits, decode, preprocess, testing};
use moe_ref::VisionTower;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, source, target] = args.as_slice() else {
        return Err("usage: picture <model directory> <image file or WxH> <output file>".into());
    };
    let checkpoint = MistralCheckpoint::open(model)?;
    let tower = VisionTower::new(&checkpoint)?;
    let vision = checkpoint.params().vision_encoder.as_ref();
    let vision = vision.ok_or("the model has no image encoder")?;
    let geometry = Geometry {
        patch: u32::try_from(vision.patch_size)?,
        merge: u32::try_from(vision.spatial_merge_size)?,
        max_side: u32::try_from(vision.max_image_size)?,
    };
    let size = source
        .split_once('x')
        .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
    let image = match size {
        Some((width, height)) => testing::picture(width, height),
        None => decode(&std::fs::read(source)?, &Limits::default())?,
    };
    let pixels = preprocess(&image, geometry)?;
    let start = Instant::now();
    let vectors = tower.encode(&pixels.data, pixels.width as usize, pixels.height as usize)?;
    println!(
        "{} x {} pixels, {} x {} tokens, {:.1} s",
        image.width(),
        image.height(),
        pixels.grid.cols,
        pixels.grid.rows,
        start.elapsed().as_secs_f64()
    );
    let bytes: Vec<u8> = vectors.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(target, bytes)?;
    Ok(())
}
