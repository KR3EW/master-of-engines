//! Resizing with the sample positions of the vendor's preprocessing: the mean over the covered
//! area where both axes shrink (or stay), two neighbours with a special weight otherwise.

use crate::decode::Rgb8;

/// The source samples of one target sample: the first, and a weight for each.
struct Taps {
    first: usize,
    weights: Vec<f32>,
}

/// Source samples per target sample, rounded twice on purpose (see the crate documentation).
fn scale(source: usize, target: usize) -> f64 {
    1.0 / (target as f64 / source as f64)
}

/// The mean over the stretch of the source a target sample covers.
fn area(source: usize, target: usize) -> Vec<Taps> {
    let scale = scale(source, target);
    (0..target)
        .map(|j| {
            let from = j as f64 * scale;
            let to = from + scale;
            let covered = scale.min(source as f64 - from);
            let end = (to.floor() as usize).min(source - 1);
            let start = (from.ceil() as usize).min(end);
            let mut taps = Taps {
                first: start,
                weights: Vec::with_capacity(end - start + 2),
            };
            // Slivers below a thousandth of a sample are dropped.
            let before = start as f64 - from;
            if before > 1e-3 && start > 0 {
                taps.first = start - 1;
                taps.weights.push((before / covered) as f32);
            }
            taps.weights
                .extend(std::iter::repeat_n((1.0 / covered) as f32, end - start));
            let after = to - end as f64;
            if after > 1e-3 {
                taps.weights
                    .push((after.min(1.0).min(covered) / covered) as f32);
            }
            taps
        })
        .collect()
}

/// Two neighbours. The second one gets weight only where the target sample reaches into it.
fn neighbours(source: usize, target: usize) -> Vec<Taps> {
    let inverse = target as f64 / source as f64;
    let scale = scale(source, target);
    (0..target)
        .map(|j| {
            let first = (j as f64 * scale).floor() as usize;
            let reach = ((j + 1) as f64 - (first + 1) as f64 * inverse) as f32;
            let second = if reach <= 0.0 {
                0.0
            } else {
                reach - reach.floor()
            };
            if first + 1 >= source {
                Taps {
                    first: source - 1,
                    weights: vec![1.0],
                }
            } else {
                Taps {
                    first,
                    weights: vec![1.0 - second, second],
                }
            }
        })
        .collect()
}

/// The picture at `width` x `height` as `[channel, row, column]`, values still `0..=255`.
///
/// Works row by row: besides the result it holds two rows.
pub(crate) fn planes(image: &Rgb8, width: usize, height: usize) -> Vec<f32> {
    let (from_width, from_height) = (image.width() as usize, image.height() as usize);
    let plane = width * height;
    let mut out = vec![0f32; 3 * plane];
    let shrinks = |source, target| scale(source, target) >= 1.0;
    let make = if shrinks(from_width, width) && shrinks(from_height, height) {
        area
    } else {
        neighbours
    };
    let (columns, rows) = (make(from_width, width), make(from_height, height));
    // A source row can feed the end of one target row and the beginning of the next.
    let mut wide = vec![0f32; 3 * width];
    let mut held = usize::MAX;
    for (y, taps) in rows.iter().enumerate() {
        for (k, &weight) in taps.weights.iter().enumerate() {
            let source = taps.first + k;
            if held != source {
                let line = &image.data()[source * from_width * 3..][..from_width * 3];
                squeeze(line, &columns, &mut wide);
                held = source;
            }
            for (channel, values) in wide.chunks_exact(width).enumerate() {
                let to = &mut out[channel * plane + y * width..][..width];
                for (to, value) in to.iter_mut().zip(values) {
                    *to += weight * value;
                }
            }
        }
    }
    out
}

/// One source row at the target width, channel after channel.
fn squeeze(line: &[u8], columns: &[Taps], out: &mut [f32]) {
    let width = columns.len();
    let pixels = line.as_chunks::<3>().0;
    for (x, taps) in columns.iter().enumerate() {
        let mut sum = [0f32; 3];
        for (pixel, &weight) in pixels[taps.first..].iter().zip(&taps.weights) {
            for (sum, &value) in sum.iter_mut().zip(pixel) {
                *sum += weight * f32::from(value);
            }
        }
        for (channel, sum) in sum.into_iter().enumerate() {
            out[channel * width + x] = sum;
        }
    }
}
