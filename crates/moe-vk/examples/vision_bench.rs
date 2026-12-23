//! Speed and accuracy of the image encoder on a device, with the real weights.
//!
//! ```text
//! vision_bench <model directory> <reference directory> <output file> [size or image]...
//! ```
//!
//! Only `params.json` and the tensors of the image branch are read. For every picture (`WxH`: the
//! test picture) the encoder runs in several forms, each a few times. If the reference directory
//! holds `<name>.f32` (the vectors of the scalar reference), the deviation from it is reported.
//! One JSON object per line goes to the output file as soon as it is known.

use std::error::Error;
use std::io::Write as _;
use std::path::Path;

use moe_format::MistralCheckpoint;
use moe_image::{Geometry, Limits, decode, preprocess, testing};
use moe_vk::vision::kern::Operands;
use moe_vk::vision::{Extra, VisionEncoder, VisionOptions, early_layers};
use moe_vk::{DeviceConfig, Gpu, Kernels};
use serde_json::json;

/// Runs of every form; the first one builds kernels and is not counted.
const RUNS: usize = 4;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, references, target, pictures @ ..] = args.as_slice() else {
        return Err("usage: vision_bench <model> <references> <output> [WxH or image]...".into());
    };
    let mut out = std::fs::File::create(target)?;
    let checkpoint = MistralCheckpoint::open(model)?;
    let config = DeviceConfig {
        cooperative: true,
        budget_s: 0.1,
        ..DeviceConfig::default()
    };
    let mut gpu = Gpu::new(config)?;
    let cache = std::env::var_os("MOE_VK_CACHE_DIR").map(Into::into);
    let mut kernels = Kernels::new(cache);
    // From the careful form to the fastest: every weight product split or a few columns only,
    // attention in six, four or two passes.
    let forms: Vec<(&str, Extra, Operands)> = vec![
        ("exact", Extra::All, Operands::Full),
        ("exact, attention in f32", Extra::All, Operands::F32),
        ("early 20 layers", early_layers(20), Operands::Full),
        ("early 10 layers", early_layers(10), Operands::Scores),
        ("listed columns", early_layers(0), Operands::Scores),
        (
            "listed columns, attention rounded",
            early_layers(0),
            Operands::Rounded,
        ),
        ("rounded", Extra::None, Operands::Rounded),
    ];
    for (form, extra, attention) in forms {
        let options = VisionOptions {
            extra,
            attention,
            ..VisionOptions::default()
        };
        let mut encoder = VisionEncoder::load(&mut gpu, &mut kernels, &checkpoint, options)?;
        for name in pictures {
            let size = name
                .split_once('x')
                .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)));
            let image = match size {
                Some((width, height)) => testing::picture(width, height),
                None => decode(&std::fs::read(name)?, &Limits::default())?,
            };
            let geometry = Geometry {
                patch: 14,
                merge: 2,
                max_side: 1540,
            };
            let pixels = preprocess(&image, geometry)?;
            let (width, height) = (pixels.width as usize, pixels.height as usize);
            let stem = Path::new(name)
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy();
            let mut seconds = Vec::new();
            let mut parts = std::collections::BTreeMap::<String, f64>::new();
            let (mut longest, mut submissions) = (0f64, 0);
            let mut first: Vec<f32> = Vec::new();
            let mut repeats = true;
            for run in 0..=RUNS {
                let mut e = encoder.begin(&mut gpu, &pixels.data, width, height)?;
                // The last run times every stage by itself.
                e.by_stage = run == RUNS;
                while !e.step(&mut gpu, &mut kernels, &encoder)? {}
                longest = longest.max(e.longest_s);
                submissions = e.submissions;
                let vectors = encoder.vectors(&gpu, &e)?;
                if run == 0 {
                    first = vectors;
                } else {
                    repeats &= vectors == first;
                    if e.by_stage {
                        parts = e.stages;
                    } else {
                        seconds.push(e.seconds);
                    }
                }
            }
            seconds.sort_by(f64::total_cmp);
            let reference = Path::new(references).join(format!("{stem}.f32"));
            let off = std::fs::read(&reference).ok().map(|bytes| {
                let want = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b));
                deviation(&first, &want.collect::<Vec<f32>>())
            });
            let line = json!({
                "picture": stem,
                "tokens": pixels.grid.image_tokens(),
                "form": form,
                "median_s": seconds[seconds.len() / 2],
                "all_s": seconds,
                "longest_submission_s": longest,
                "submissions": submissions,
                "same_bits_every_run": repeats,
                "deviation": off.map(|(rms, cos)| json!({"rms": rms, "worst_one_minus_cos": cos})),
                "stages_s": parts,
            });
            writeln!(out, "{line}")?;
            out.flush()?;
            println!("{line}");
        }
        encoder.free(&mut gpu);
    }
    Ok(())
}

/// RMS of the difference over the RMS of the reference, and the worst direction of a token.
fn deviation(got: &[f32], want: &[f32]) -> (f64, f64) {
    if got.len() != want.len() {
        return (f64::NAN, f64::NAN);
    }
    let (mut error, mut square, mut worst) = (0f64, 0f64, 0f64);
    for (a, b) in got
        .as_chunks::<3072>()
        .0
        .iter()
        .zip(want.as_chunks::<3072>().0)
    {
        let (mut aa, mut bb, mut ab) = (0f64, 0f64, 0f64);
        for (a, b) in a.iter().zip(b) {
            let (a, b) = (f64::from(*a), f64::from(*b));
            error += (a - b).powi(2);
            (aa, bb, ab) = (aa + a * a, bb + b * b, ab + a * b);
        }
        square += bb;
        worst = worst.max(1.0 - ab / (aa * bb).sqrt());
    }
    ((error / square).sqrt(), worst)
}
