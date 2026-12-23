//! The image branch: encoder, patch merger and adapter, from normalised pixels to the input
//! vectors of the text model. Written after the model specification, in plain `f32`.
//!
//! The weights are decoded layer by layer while a picture is computed and dropped again: as
//! `f32` the branch of Mistral 5 Nano has 6.7 GB, one layer 0.2 GB. A picture is always
//! computed alone; several pictures of a prompt do not see each other here.

use moe_format::mistral::{VisionLayerPart, VisionPart, expected_shape};
use moe_format::params::VisionEncoderParams;
use moe_format::{MistralCheckpoint, TensorKey};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::math::{rms_norm, silu};

/// A weight matrix stored input by input: entry `[i][r]` weighs input `i` in output `r`.
struct Columns {
    outputs: usize,
    data: Vec<f32>,
}

/// `out[r] = Σ_i factors[i] · rows[i][r]`, every sum in the order of `i`.
///
/// The sums are the ones of [`crate::math::dot`], but neighbouring outputs are computed
/// together, which the compiler turns into vector instructions.
fn combine(rows: &[f32], factors: &[f32], out: &mut [f32]) {
    let n = out.len();
    assert_eq!(rows.len(), n * factors.len());
    out.fill(0.0);
    let (groups, rest) = factors.as_chunks::<4>();
    let (grouped, left) = rows.split_at(groups.len() * 4 * n);
    for (f, block) in groups.iter().zip(grouped.chunks_exact(4 * n)) {
        let (a, block) = block.split_at(n);
        let (b, block) = block.split_at(n);
        let (c, d) = block.split_at(n);
        for ((((out, a), b), c), d) in out.iter_mut().zip(a).zip(b).zip(c).zip(d) {
            *out = *out + f[0] * a + f[1] * b + f[2] * c + f[3] * d;
        }
    }
    for (f, row) in rest.iter().zip(left.chunks_exact(n)) {
        for (out, value) in out.iter_mut().zip(row) {
            *out += f * value;
        }
    }
}

/// `[rows][cols]` to `[cols][rows]`.
fn transpose(data: &[f32], cols: usize) -> Vec<f32> {
    // Columns taken along per walk over the rows: one cache line of them.
    const TOGETHER: usize = 16;
    let rows = data.len() / cols;
    let mut out = vec![0f32; data.len()];
    out.par_chunks_mut(rows * TOGETHER)
        .enumerate()
        .for_each(|(group, out)| {
            let first = group * TOGETHER;
            let count = out.len() / rows;
            for (r, row) in data.chunks_exact(cols).enumerate() {
                for (c, value) in row[first..first + count].iter().enumerate() {
                    out[c * rows + r] = *value;
                }
            }
        });
    out
}

/// The matrix applied to every row of `x`.
fn apply(w: &Columns, x: &[f32]) -> Vec<f32> {
    let inputs = w.data.len() / w.outputs;
    let mut out = vec![0f32; x.len() / inputs * w.outputs];
    out.par_chunks_exact_mut(w.outputs)
        .zip(x.par_chunks_exact(inputs))
        .for_each(|(out, x)| combine(&w.data, x, out));
    out
}

fn normed(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    x.par_chunks_exact(gain.len())
        .flat_map_iter(|row| rms_norm(row, gain, eps))
        .collect()
}

fn add(x: &mut [f32], update: &[f32]) {
    for (x, u) in x.iter_mut().zip(update) {
        *x += u;
    }
}

/// GELU with the tanh approximation.
fn gelu(x: f32) -> f32 {
    let inner = (2.0 / std::f32::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// Turns the neighbouring pairs of every head of a row by the angles of its patch.
fn turn(row: &mut [f32], turns: &[[f32; 2]]) {
    for head in row.chunks_exact_mut(2 * turns.len()) {
        for (pair, [cos, sin]) in head.as_chunks_mut::<2>().0.iter_mut().zip(turns) {
            let [a, b] = *pair;
            *pair = [a * cos - b * sin, a * sin + b * cos];
        }
    }
}

/// The image branch of a checkpoint.
pub struct VisionTower<'a> {
    checkpoint: &'a MistralCheckpoint,
    params: &'a VisionEncoderParams,
    eps: f32,
}

impl<'a> VisionTower<'a> {
    /// Checks that the checkpoint has the image branch this code computes, every tensor in its
    /// expected shape. Reads no weights.
    ///
    /// # Errors
    /// If `params.json` has no image branch or one of another kind, or a tensor is missing or
    /// has another shape.
    pub fn new(checkpoint: &'a MistralCheckpoint) -> Result<Self> {
        let refuse = |why: &str| Error::Weights(format!("image encoder: {why}"));
        let params = checkpoint.params();
        let v = params
            .vision_encoder
            .as_ref()
            .ok_or_else(|| refuse("the model has none"))?;
        if v.mm_projector_id != "patch_merge"
            || !v.add_pre_mm_projector_layer_norm
            || v.adapter_bias
            || !v.projector_gelu_tanh_approximate
        {
            return Err(refuse("a projector of another kind"));
        }
        let heads = v.num_attention_heads;
        if heads == 0
            || v.num_channels != 3
            || v.patch_size == 0
            || v.spatial_merge_size == 0
            || v.hidden_size == 0
            || !v.hidden_size.is_multiple_of(heads)
            || !(v.hidden_size / heads).is_multiple_of(4)
        {
            return Err(refuse("sizes that do not fit together"));
        }
        let layers = (0..v.num_hidden_layers)
            .flat_map(|index| VisionLayerPart::ALL.map(|part| VisionPart::Layer { index, part }));
        let parts = [
            VisionPart::PatchConv,
            VisionPart::LnPre,
            VisionPart::PreProjectorNorm,
            VisionPart::PatchMerger,
            VisionPart::AdapterIn,
            VisionPart::AdapterOut,
        ];
        for part in parts.into_iter().chain(layers) {
            let key = TensorKey::Vision(part);
            let view = checkpoint.weight(&key)?;
            if expected_shape(&key, params).as_deref() != Some(view.shape()) {
                return Err(refuse(&format!("`{}` has another shape", view.name())));
            }
        }
        Ok(VisionTower {
            checkpoint,
            params: v,
            eps: params.norm_eps as f32,
        })
    }

    fn values(&self, part: VisionPart) -> Result<Vec<f32>> {
        Ok(self
            .checkpoint
            .weight(&TensorKey::Vision(part))?
            .decode_f32()?)
    }

    /// A matrix; the first axis counts outputs, all others together inputs.
    fn matrix(&self, part: VisionPart) -> Result<Columns> {
        let view = self.checkpoint.weight(&TensorKey::Vision(part))?;
        let outputs = view.shape()[0];
        let data = view.decode_f32()?;
        let inputs = data.len() / outputs;
        Ok(Columns {
            outputs,
            data: transpose(&data, inputs),
        })
    }

    /// Input vectors of a picture, one of the text model's width per image token, row by row.
    ///
    /// `pixels` are the normalised values `[channel, row, column]`.
    ///
    /// # Errors
    /// If the sides are not whole tokens, `pixels` has another length, or a weight cannot be
    /// read.
    pub fn encode(&self, pixels: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        self.encode_traced(pixels, width, height, &mut |_, _| {})
    }

    /// [`VisionTower::encode`], handing every stage to `trace` under the name of its golden file.
    ///
    /// # Errors
    /// As [`VisionTower::encode`].
    pub fn encode_traced(
        &self,
        pixels: &[f32],
        width: usize,
        height: usize,
        trace: &mut dyn FnMut(&str, &[f32]),
    ) -> Result<Vec<f32>> {
        let (patch, merge) = (self.params.patch_size, self.params.spatial_merge_size);
        let cell = patch * merge;
        if width == 0
            || height == 0
            || !width.is_multiple_of(cell)
            || !height.is_multiple_of(cell)
            || width.max(height) > self.params.max_image_size
            || pixels.len() != 3 * width * height
        {
            return Err(Error::Limit(format!(
                "a picture of {width} x {height} pixels with {} values",
                pixels.len()
            )));
        }
        let (cols, rows) = (width / patch, height / patch);

        // Patches row by row, each as [channel, row, column].
        let mut x = Vec::with_capacity(pixels.len());
        for y in 0..rows {
            for column in 0..cols {
                for plane in pixels.chunks_exact(width * height) {
                    for line in 0..patch {
                        let at = (y * patch + line) * width + column * patch;
                        x.extend_from_slice(&plane[at..at + patch]);
                    }
                }
            }
        }
        let mut h = apply(&self.matrix(VisionPart::PatchConv)?, &x);
        drop(x);
        trace("patch", &h);
        h = normed(&h, &self.values(VisionPart::LnPre)?, self.eps);
        trace("ln_pre", &h);

        let turns = self.turns(cols, rows);
        for index in 0..self.params.num_hidden_layers {
            let part = |part| VisionPart::Layer { index, part };
            let x = normed(
                &h,
                &self.values(part(VisionLayerPart::AttentionNorm))?,
                self.eps,
            );
            add(&mut h, &self.attention(index, &x, &turns)?);
            trace(&format!("after_attention.{index}"), &h);

            let x = normed(&h, &self.values(part(VisionLayerPart::FfnNorm))?, self.eps);
            let mut inner = apply(&self.matrix(part(VisionLayerPart::FeedForwardW1))?, &x);
            let gate = apply(&self.matrix(part(VisionLayerPart::FeedForwardW3))?, &x);
            for (a, b) in inner.iter_mut().zip(&gate) {
                *a = silu(*a) * b;
            }
            let u = apply(&self.matrix(part(VisionLayerPart::FeedForwardW2))?, &inner);
            add(&mut h, &u);
            trace(&format!("after_ffn.{index}"), &h);
        }
        h = normed(&h, &self.values(VisionPart::PreProjectorNorm)?, self.eps);
        trace("pre_norm", &h);

        // The patches of a token side by side, value by value: all patches' value 0 first.
        let d = self.params.hidden_size;
        let mut joined = Vec::with_capacity(h.len());
        for y in (0..rows).step_by(merge) {
            for column in (0..cols).step_by(merge) {
                for k in 0..d {
                    for i in 0..merge {
                        for j in 0..merge {
                            joined.push(h[((y + i) * cols + column + j) * d + k]);
                        }
                    }
                }
            }
        }
        let merged = apply(&self.matrix(VisionPart::PatchMerger)?, &joined);
        trace("merged", &merged);
        let mut t = apply(&self.matrix(VisionPart::AdapterIn)?, &merged);
        for value in &mut t {
            *value = gelu(*value);
        }
        let out = apply(&self.matrix(VisionPart::AdapterOut)?, &t);
        trace("out", &out);
        Ok(out)
    }

    /// Cosine and sine per patch and pair of a head. The first half of the pairs turns with
    /// the row of the patch, the second with its column; they take alternate frequencies.
    fn turns(&self, cols: usize, rows: usize) -> Vec<Vec<[f32; 2]>> {
        let pairs = self.params.hidden_size / self.params.num_attention_heads / 2;
        let frequency = |t: usize| self.params.rope_theta.powf(-(t as f64) / pairs as f64);
        let mut out = Vec::with_capacity(cols * rows);
        for y in 0..rows {
            for x in 0..cols {
                let of_row = (0..pairs).step_by(2).map(|t| y as f64 * frequency(t));
                let of_column = (1..pairs).step_by(2).map(|t| x as f64 * frequency(t));
                out.push(
                    of_row
                        .chain(of_column)
                        .map(|angle| [angle.cos() as f32, angle.sin() as f32])
                        .collect(),
                );
            }
        }
        out
    }

    /// Every patch attends to every patch of the picture.
    fn attention(&self, index: usize, x: &[f32], turns: &[Vec<[f32; 2]>]) -> Result<Vec<f32>> {
        let part = |part| self.matrix(VisionPart::Layer { index, part });
        let d = self.params.hidden_size;
        let heads = self.params.num_attention_heads;
        let dh = d / heads;
        let n = turns.len();
        let turned = |mut values: Vec<f32>| {
            values
                .par_chunks_exact_mut(d)
                .zip(turns)
                .for_each(|(row, turns)| turn(row, turns));
            values
        };
        let q = turned(apply(&part(VisionLayerPart::Wq)?, x));
        let k = turned(apply(&part(VisionLayerPart::Wk)?, x));
        let v = apply(&part(VisionLayerPart::Wv)?, x);
        // Keys value by value, so that one query meets all patches at once.
        let k = transpose(&k, d);
        let v: Vec<Vec<f32>> = (0..heads)
            .map(|h| {
                v.chunks_exact(d)
                    .flat_map(|row| &row[h * dh..(h + 1) * dh])
                    .copied()
                    .collect()
            })
            .collect();
        let scale = (dh as f32).sqrt();
        let mut out = vec![0f32; n * d];
        out.par_chunks_exact_mut(d)
            .zip(q.par_chunks_exact(d))
            .for_each_init(
                || vec![0f32; n],
                |weights, (out, q)| {
                    for h in 0..heads {
                        let keys = &k[h * dh * n..(h + 1) * dh * n];
                        combine(keys, &q[h * dh..(h + 1) * dh], weights);
                        let top = weights.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut sum = 0f32;
                        for w in weights.iter_mut() {
                            *w = ((*w - top) / scale).exp();
                            sum += *w;
                        }
                        for w in weights.iter_mut() {
                            *w /= sum;
                        }
                        combine(&v[h], weights, &mut out[h * dh..(h + 1) * dh]);
                    }
                },
            );
        Ok(apply(&part(VisionLayerPart::Wo)?, &out))
    }
}
