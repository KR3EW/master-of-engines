//! The forward pass of whole texts, one block after the other: all tokens go through a block
//! before the next one is read. Every weight is read once however many tokens there are, and
//! only the matrices of one block are in memory.
//!
//! **The same bits everywhere.** The values decide how weights are packed on the machine of the
//! user, and packing has to give the same file on every machine. So nothing here depends on the
//! number of threads, on the vector width or on the maths library of the system: products are
//! sums of eight fixed lanes without fused operations, and `exp`, `tanh` and `ln` are computed
//! below from additions, multiplications and divisions, which IEEE 754 defines exactly.
//!
//! The sums run in another order than in [`crate::RefBackend`], so the values agree with it
//! closely, not bit for bit.

use moe_core::weights::{
    AttnWeights, BlockWeights, Connection, DenseWeights, FfnWeights, GdpWeights, MixerWeights,
    ModelWeights, MoeWeights,
};
use moe_core::{ModelDesc, TokenId};
use moe_format::{MistralCheckpoint, WeightView};
use moe_pack::lanes::{dot, panel, turn};
use moe_pack::{PackFormat, ScaleSearch};
use rayon::prelude::*;

use crate::{Error, Result};

/// `exp` in double precision from basic operations; within a few units of the last place.
fn exp(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x > 709.0 {
        return f64::INFINITY;
    }
    if x < -708.0 {
        return 0.0;
    }
    let k = (x * std::f64::consts::LOG2_E + 0.5).floor();
    // ln 2 in two parts, so that the reduction loses nothing.
    let r = (x - k * 6.931_471_803_691_238e-1) - k * 1.908_214_929_270_587_7e-10;
    let mut sum = 1.0;
    let mut n = 14.0;
    while n >= 1.0 {
        sum = 1.0 + sum * r / n;
        n -= 1.0;
    }
    sum * f64::from_bits(((k as i64 + 1023) as u64) << 52)
}

/// Natural logarithm of a normal positive number, from basic operations.
fn ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let q = s * s;
    let mut sum = 0.0;
    let mut n = 27.0;
    while n >= 1.0 {
        sum = sum * q + 1.0 / n;
        n -= 2.0;
    }
    2.0 * s * sum + e as f64 * std::f64::consts::LN_2
}

fn sigmoid(x: f32) -> f32 {
    (1.0 / (1.0 + exp(-f64::from(x)))) as f32
}

fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        ln(1.0 + exp(f64::from(x))) as f32
    }
}

/// `(max(0, c · tanh(x / c)))²`.
fn act(x: f32, clamp: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    let e = exp(2.0 * f64::from(x) / f64::from(clamp));
    let t = if e.is_finite() {
        (f64::from(clamp) * ((e - 1.0) / (e + 1.0))) as f32
    } else {
        clamp
    };
    t * t
}

/// `X Wᵀ`: one row of outputs per token.
pub fn product(x: &[f32], w: &[f32], cols: usize, parallel: bool) -> Vec<f32> {
    // Rows of a panel stay in the cache of a core while all tokens pass.
    const ROWS: usize = 32;
    let tokens = x.len() / cols;
    let rows = w.len() / cols;
    let mut by_row = vec![0f32; tokens * rows];
    if tokens == 0 {
        return by_row;
    }
    let work = |(w, out): (&[f32], &mut [f32])| {
        turn();
        panel(x, w, cols, out);
    };
    let mut out = vec![0f32; tokens * rows];
    let turn = |(t, out): (usize, &mut [f32]), by_row: &[f32]| {
        for (r, v) in out.iter_mut().enumerate() {
            *v = by_row[r * tokens + t];
        }
    };
    if parallel {
        w.par_chunks(ROWS * cols)
            .zip(by_row.par_chunks_mut(ROWS * tokens))
            .for_each(work);
        out.par_chunks_mut(rows)
            .enumerate()
            .for_each(|p| turn(p, &by_row));
    } else {
        w.chunks(ROWS * cols)
            .zip(by_row.chunks_mut(ROWS * tokens))
            .for_each(work);
        out.chunks_mut(rows)
            .enumerate()
            .for_each(|p| turn(p, &by_row));
    }
    out
}

fn rms_scale(x: &[f32], eps: f32) -> f32 {
    1.0 / (dot(x, x) / x.len() as f32 + eps).sqrt()
}

/// Asked for the values of a matrix right before its product: the matrix, the inputs of all
/// tokens, and which input of the block that is (matrices with the same number read the same).
/// What it returns is used in place of the matrix.
pub type Matrix<'m> = dyn FnMut(&WeightView<'_>, &[f32], u8) -> Result<Vec<f32>> + 'm;

/// The inputs of a block, as [`Matrix`] names them.
const MIXER: u8 = 0;
const MIXER_OUT: u8 = 1;
const FFN: u8 = 2;
const FFN_INNER: u8 = 3;
const SHORTCUT: u8 = 4;
const LATENT: u8 = 5;

/// The weights the reference computes with: the vendor's rounding for FP8 tensors.
pub fn exact(view: &WeightView<'_>) -> Result<Vec<f32>> {
    Ok(moe_pack::effective_weights(
        view,
        PackFormat::Keep,
        ScaleSearch::Max,
    )?)
}

/// Texts on their way through the model.
#[derive(Clone)]
pub struct Lane {
    /// First token and length of each text.
    texts: Vec<(usize, usize)>,
    /// The residual streams of every token, one after the other.
    streams: Vec<f32>,
}

/// A checkpoint, opened for passes block by block.
pub struct Blocks<'a> {
    desc: &'a ModelDesc,
    weights: ModelWeights<'a>,
}

impl<'a> Blocks<'a> {
    /// Checks the tensors against the description; reads no weights yet.
    pub fn new(checkpoint: &'a MistralCheckpoint, desc: &'a ModelDesc) -> Result<Self> {
        Ok(Blocks {
            desc,
            weights: ModelWeights::bind(checkpoint, desc)?,
        })
    }

    /// Number of blocks.
    pub fn len(&self) -> usize {
        self.weights.blocks.len()
    }

    /// Pattern position of the mixer of a block.
    pub fn position(&self, index: usize) -> usize {
        self.weights.blocks[index].mixer_position
    }

    /// Whether the model has no blocks.
    pub fn is_empty(&self) -> bool {
        self.weights.blocks.is_empty()
    }

    /// The router bias of a block; empty without experts.
    pub fn router_bias(&self, index: usize) -> Result<Vec<f32>> {
        match &self.weights.blocks[index].ffn {
            Some((_, _, FfnWeights::Moe(w))) => exact(&w.router_bias),
            _ => Ok(Vec::new()),
        }
    }

    /// The output matrix.
    pub fn output(&self) -> &WeightView<'a> {
        &self.weights.output
    }

    /// The texts before the first block.
    pub fn start(&self, texts: &[Vec<TokenId>]) -> Result<Lane> {
        let d = self.desc.dim;
        let table = &self.weights.embedding;
        let vocab = table.shape()[0];
        let mut lane = Lane {
            texts: Vec::new(),
            streams: Vec::new(),
        };
        let mut at = 0;
        for text in texts {
            // Longer texts would need the selection of the sparse attention.
            if text.is_empty() || text.len() > self.desc.attn.topk {
                return Err(Error::Weights("a text is empty or too long".into()));
            }
            lane.texts.push((at, text.len()));
            at += text.len();
            for &token in text {
                if token as usize >= vocab {
                    return Err(Error::TokenOutOfRange { token, vocab });
                }
                let mut row = vec![0f32; d];
                table.decode_rows_into(token as usize, 1, &mut row)?;
                for _ in 0..self.desc.streams {
                    lane.streams.extend_from_slice(&row);
                }
            }
        }
        Ok(lane)
    }

    /// One block. Matrices of the trunk come from `matrix`; the routed experts are used as
    /// stored.
    pub fn step(&self, index: usize, lane: &mut Lane, matrix: &mut Matrix<'_>) -> Result<()> {
        let block: &BlockWeights<'_> = &self.weights.blocks[index];
        let mut conn = self.connection(&block.mixer_connection)?;
        let a = self.read(lane, &conn.read, &conn.norm);
        let shortcut = match &block.ffn {
            Some((_, _, FfnWeights::Moe(w))) => {
                let factors: Vec<f32> = match &w.shortcut_read_logit {
                    Some(v) => exact(v)?.into_iter().map(sigmoid).collect(),
                    None => Vec::new(),
                };
                Some(self.read(lane, &factors, &exact(&w.shortcut_norm)?))
            }
            _ => None,
        };
        let u = match &block.mixer {
            MixerWeights::Gdp(w) => self.gdp(w, &a, &lane.texts, matrix)?,
            MixerWeights::Attention(w) => self.attention(w, &a, &lane.texts, matrix)?,
        };
        drop(a);
        self.write(lane, &conn, &u);
        let Some((_, c, ffn)) = &block.ffn else {
            return Ok(());
        };
        conn = self.connection(c)?;
        let f = self.read(lane, &conn.read, &conn.norm);
        let u = match ffn {
            FfnWeights::Dense(DenseWeights { w1, w2 }) => self.pair(w1, w2, &f, matrix)?,
            FfnWeights::Moe(w) => self.moe(w, &shortcut.unwrap_or_default(), &f, matrix)?,
        };
        self.write(lane, &conn, &u);
        Ok(())
    }

    /// The final states after the last block, one row per token.
    pub fn finish(&self, lane: &Lane) -> Result<Vec<f32>> {
        let factors: Vec<f32> = exact(&self.weights.readout_logit)?
            .into_iter()
            .map(sigmoid)
            .collect();
        Ok(self.read(lane, &factors, &exact(&self.weights.final_norm)?))
    }

    fn connection(&self, c: &Connection<'_>) -> Result<Conn> {
        let forget = self.desc.max_forget;
        Ok(Conn {
            norm: exact(&c.norm)?,
            read: exact(&c.read_logit)?.into_iter().map(sigmoid).collect(),
            write: exact(&c.write_logit)?
                .into_iter()
                .map(|w| 2.0 * sigmoid(w))
                .collect(),
            keep: exact(&c.retention_logit)?
                .into_iter()
                .map(|k| 1.0 - forget * sigmoid(-k))
                .collect(),
        })
    }

    fn read(&self, lane: &Lane, factors: &[f32], gain: &[f32]) -> Vec<f32> {
        let (d, s) = (self.desc.dim, self.desc.streams);
        let mut out = vec![0f32; lane.streams.len() / s];
        out.par_chunks_mut(d)
            .zip(lane.streams.par_chunks(s * d))
            .for_each(|(out, streams)| {
                for (stream, factor) in streams.chunks_exact(d).zip(factors) {
                    for (o, v) in out.iter_mut().zip(stream) {
                        *o += factor * v;
                    }
                }
                let scale = rms_scale(out, self.desc.norm_eps);
                for (o, g) in out.iter_mut().zip(gain) {
                    *o = *o * scale * g;
                }
            });
        out
    }

    fn write(&self, lane: &mut Lane, conn: &Conn, update: &[f32]) {
        let (d, s) = (self.desc.dim, self.desc.streams);
        lane.streams
            .par_chunks_mut(s * d)
            .zip(update.par_chunks(d))
            .for_each(|(streams, u)| {
                for (stream, (keep, gain)) in streams
                    .chunks_exact_mut(d)
                    .zip(conn.keep.iter().zip(&conn.write))
                {
                    for (x, u) in stream.iter_mut().zip(u) {
                        *x = keep * *x + gain * u;
                    }
                }
            });
    }

    fn gdp(
        &self,
        w: &GdpWeights<'_>,
        a: &[f32],
        texts: &[(usize, usize)],
        matrix: &mut Matrix<'_>,
    ) -> Result<Vec<f32>> {
        let g = &self.desc.gdp;
        let d = self.desc.dim;
        let (heads, dk, dv, steps, kernel) =
            (g.heads, g.key_dim, g.value_dim, g.householder, g.kernel);
        let mut mul = |v: &WeightView<'_>| -> Result<Vec<f32>> {
            Ok(product(a, &matrix(v, a, MIXER)?, d, true))
        };
        let parts = [mul(&w.wq)?, mul(&w.wk)?, mul(&w.wv)?];
        let (gate, delta, beta) = (mul(&w.wo_gate)?, mul(&w.w_decay)?, mul(&w.w_beta)?);
        let widths = [heads * dk, heads * steps * dk, heads * steps * dv];
        let conv = [exact(&w.conv_q)?, exact(&w.conv_k)?, exact(&w.conv_v)?];
        let (a_log, dt_bias, o_norm) = (exact(&w.a_log)?, exact(&w.dt_bias)?, exact(&w.o_norm)?);
        let eps = self.desc.norm_eps;
        // `silu` of the causal convolution of one channel at token `t` of a text.
        let channel = |part: usize, first: usize, t: usize, ch: usize| -> f32 {
            let taps = &conv[part][ch * kernel..(ch + 1) * kernel];
            let mut sum = 0f32;
            for (j, tap) in taps.iter().enumerate() {
                // Tap `kernel - 1` is the current token; before the text there is nothing.
                if let Some(at) = (t + j + 1).checked_sub(kernel) {
                    sum += tap * parts[part][(first + at) * widths[part] + ch];
                }
            }
            silu(sum)
        };
        // Heads do not see each other: one task per text and head.
        let tasks: Vec<(usize, usize, usize)> = texts
            .iter()
            .flat_map(|&(first, n)| (0..heads).map(move |h| (first, n, h)))
            .collect();
        let done: Vec<Vec<f32>> = tasks
            .par_iter()
            .map(|&(first, n, h)| {
                turn();
                let mut z = vec![0f32; dv * dk];
                let mut out = vec![0f32; n * dv];
                let mut k_hat = vec![0f32; dk];
                let mut q_hat = vec![0f32; dk];
                let root = (dk as f32).sqrt();
                for (t, y) in out.chunks_exact_mut(dv).enumerate() {
                    let at = first + t;
                    let decay = exp(f64::from(a_log[h])) as f32
                        * softplus(delta[at * heads + h] + dt_bias[h]);
                    let gamma = exp(f64::from(-decay)) as f32;
                    for v in &mut z {
                        *v *= gamma;
                    }
                    for j in 0..steps {
                        let hj = h * steps + j;
                        for (i, v) in k_hat.iter_mut().enumerate() {
                            *v = channel(1, first, t, hj * dk + i);
                        }
                        let norm = (dot(&k_hat, &k_hat) + crate::forward::GDP_KEY_EPS).sqrt();
                        for v in &mut k_hat {
                            *v /= norm;
                        }
                        let b = sigmoid(beta[at * heads * steps + hj]);
                        for (r, row) in z.chunks_exact_mut(dk).enumerate() {
                            let target = channel(2, first, t, hj * dv + r);
                            let step = b * (target - dot(row, &k_hat));
                            for (v, k) in row.iter_mut().zip(&k_hat) {
                                *v += step * k;
                            }
                        }
                    }
                    for (i, v) in q_hat.iter_mut().enumerate() {
                        *v = channel(0, first, t, h * dk + i);
                    }
                    let norm = (dot(&q_hat, &q_hat) + crate::forward::GDP_KEY_EPS).sqrt();
                    for v in &mut q_hat {
                        *v = *v / norm / root;
                    }
                    for (r, (v, row)) in y.iter_mut().zip(z.chunks_exact(dk)).enumerate() {
                        *v = dot(row, &q_hat) * silu(gate[at * heads * dv + h * dv + r]);
                    }
                    let scale = rms_scale(y, eps);
                    for (r, v) in y.iter_mut().enumerate() {
                        *v = *v * scale * o_norm[h * dv + r];
                    }
                }
                out
            })
            .collect();
        let width = heads * dv;
        let mut mixed = vec![0f32; a.len() / d * width];
        for (&(first, _, h), part) in tasks.iter().zip(&done) {
            for (t, y) in part.chunks_exact(dv).enumerate() {
                let at = (first + t) * width + h * dv;
                mixed[at..at + dv].copy_from_slice(y);
            }
        }
        let wo = matrix(&w.wo, &mixed, MIXER_OUT)?;
        Ok(product(&mixed, &wo, width, true))
    }

    fn attention(
        &self,
        w: &AttnWeights<'_>,
        a: &[f32],
        texts: &[(usize, usize)],
        matrix: &mut Matrix<'_>,
    ) -> Result<Vec<f32>> {
        let d = self.desc.dim;
        let (heads, da) = (self.desc.attn.heads, self.desc.attn.head_dim);
        let mut mul = |v: &WeightView<'_>| -> Result<Vec<f32>> {
            Ok(product(a, &matrix(v, a, MIXER)?, d, true))
        };
        let (q, k, v) = (mul(&w.wq)?, mul(&w.wk)?, mul(&w.wv)?);
        let first_of: Vec<usize> = texts
            .iter()
            .flat_map(|&(first, n)| std::iter::repeat_n(first, n))
            .collect();
        let width = heads * da;
        let root = (da as f32).sqrt();
        let mut mixed = vec![0f32; a.len() / d * width];
        mixed
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(at, out)| {
                let first = first_of[at];
                for (h, out) in out.chunks_exact_mut(da).enumerate() {
                    let qh = &q[at * width + h * da..][..da];
                    let logits: Vec<f32> = (first..=at)
                        .map(|s| dot(qh, &k[s * da..(s + 1) * da]) / root)
                        .collect();
                    let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let weights: Vec<f32> = logits
                        .iter()
                        .map(|l| exp(f64::from(l - peak)) as f32)
                        .collect();
                    let mut sum = 0f32;
                    for v in &weights {
                        sum += v;
                    }
                    for (weight, s) in weights.iter().zip(first..) {
                        let weight = weight / sum;
                        for (o, v) in out.iter_mut().zip(&v[s * da..(s + 1) * da]) {
                            *o += weight * v;
                        }
                    }
                }
            });
        let wo = matrix(&w.wo, &mixed, MIXER_OUT)?;
        Ok(product(&mixed, &wo, width, true))
    }

    /// `w2 · act(w1 · f)`.
    fn pair(
        &self,
        w1: &WeightView<'_>,
        w2: &WeightView<'_>,
        f: &[f32],
        matrix: &mut Matrix<'_>,
    ) -> Result<Vec<f32>> {
        let clamp = self.desc.act_clamp;
        let mut inner = product(f, &matrix(w1, f, FFN)?, w1.shape()[1], true);
        inner.par_iter_mut().for_each(|v| *v = act(*v, clamp));
        let w = matrix(w2, &inner, FFN_INNER)?;
        Ok(product(&inner, &w, w2.shape()[1], true))
    }

    fn moe(
        &self,
        w: &MoeWeights<'_>,
        z: &[f32],
        f: &[f32],
        matrix: &mut Matrix<'_>,
    ) -> Result<Vec<f32>> {
        let m = &self.desc.moe;
        let d = self.desc.dim;
        let tokens = z.len() / d;
        let bias = exact(&w.router_bias)?;
        let mut p = product(z, &matrix(&w.gate, z, SHORTCUT)?, d, true);
        p.par_iter_mut().for_each(|v| *v = sigmoid(*v));
        // The largest score first, the lower number wins a tie; the bias is not in the weight.
        let chosen: Vec<Vec<usize>> = p
            .par_chunks(m.experts)
            .map(|p| {
                let key = |e: usize| {
                    let k = p[e] + bias[e];
                    if k.is_nan() { f32::INFINITY } else { k + 0.0 }
                };
                let mut order: Vec<usize> = (0..m.experts).collect();
                order.sort_by(|&x, &y| key(y).total_cmp(&key(x)).then(x.cmp(&y)));
                order.truncate(m.top_k);
                order
            })
            .collect();
        let r = product(z, &matrix(&w.down, z, SHORTCUT)?, d, true);
        let mut users: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m.experts];
        for (t, list) in chosen.iter().enumerate() {
            for (place, &e) in list.iter().enumerate() {
                users[e].push((t, place));
            }
        }
        let l = m.latent;
        let clamp = self.desc.act_clamp;
        let outputs: Vec<Vec<f32>> = users
            .par_iter()
            .enumerate()
            .map(|(e, users)| -> Result<Vec<f32>> {
                if users.is_empty() {
                    return Ok(Vec::new());
                }
                let x: Vec<f32> = users
                    .iter()
                    .flat_map(|&(t, _)| &r[t * l..(t + 1) * l])
                    .copied()
                    .collect();
                let mut inner = product(&x, &w.expert_w1[e].decode_f32()?, l, false);
                for v in &mut inner {
                    *v = act(*v, clamp);
                }
                Ok(product(
                    &inner,
                    &w.expert_w2[e].decode_f32()?,
                    m.hidden,
                    false,
                ))
            })
            .collect::<Result<_>>()?;
        // Back to the tokens, in the order of the selection.
        let mut place = vec![(0usize, 0usize); tokens * m.top_k];
        for (e, users) in users.iter().enumerate() {
            for (i, &(t, at)) in users.iter().enumerate() {
                place[t * m.top_k + at] = (e, i);
            }
        }
        let gain = exact(&w.norm)?;
        let mut latent = vec![0f32; tokens * l];
        latent.par_chunks_mut(l).enumerate().for_each(|(t, out)| {
            let p = &p[t * m.experts..(t + 1) * m.experts];
            let mut total = 0f32;
            for &e in &chosen[t] {
                total += p[e];
            }
            for &(e, i) in &place[t * m.top_k..(t + 1) * m.top_k] {
                let weight = m.routed_scale * p[e] / total;
                for (o, v) in out.iter_mut().zip(&outputs[e][i * l..(i + 1) * l]) {
                    *o += weight * v;
                }
            }
            let scale = rms_scale(out, self.desc.norm_eps);
            for (o, g) in out.iter_mut().zip(&gain) {
                *o = *o * scale * g;
            }
        });
        drop(outputs);
        let mut u = product(&latent, &matrix(&w.up, &latent, LATENT)?, l, true);
        let shared = self.pair(&w.shared_w1, &w.shared_w2, f, matrix)?;
        for (u, s) in u.iter_mut().zip(&shared) {
            *u += s;
        }
        Ok(u)
    }
}

/// The gates of a sublayer as factors.
struct Conn {
    norm: Vec<f32>,
    read: Vec<f32>,
    write: Vec<f32>,
    keep: Vec<f32>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_functions_are_accurate() {
        for i in -4000..4000 {
            let x = f64::from(i) * 0.017;
            assert!((exp(x) / x.exp() - 1.0).abs() < 1e-14, "exp {x}");
            let y = x.exp();
            assert!((ln(y) - x).abs() < 1e-13 * (1.0 + x.abs()), "ln {y}");
        }
        for (x, clamp) in [
            (-1.0f32, 16.0f32),
            (0.0, 16.0),
            (0.3, 16.0),
            (40.0, 16.0),
            (9e9, 16.0),
        ] {
            let t = (clamp * (x / clamp).tanh()).max(0.0);
            assert!((act(x, clamp) - t * t).abs() <= 1e-5 * t * t);
        }
    }

    /// `cargo test --release -p moe-ref speed -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn speed() {
        let (tokens, rows, cols) = (1536, 1024, 3072);
        let (x, w) = (vec![0.5f32; tokens * cols], vec![0.25f32; rows * cols]);
        for parallel in [false, true] {
            let t = std::time::Instant::now();
            std::hint::black_box(product(&x, &w, cols, parallel));
            eprintln!(
                "parallel {parallel}: {:.1} GFMA/s",
                (tokens * rows * cols) as f64 / 1e9 / t.elapsed().as_secs_f64()
            );
        }
    }

    #[test]
    fn a_product_does_not_depend_on_how_it_is_split() {
        let (tokens, rows, cols) = (11, 75, 90);
        let mut s = 1u32;
        let mut noise = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    (s >> 8) as f32 / 8_388_608.0 - 1.0
                })
                .collect()
        };
        let (x, w) = (noise(tokens * cols), noise(rows * cols));
        let all = product(&x, &w, cols, true);
        assert_eq!(all, product(&x, &w, cols, false));
        for t in 0..tokens {
            for r in 0..rows {
                let one = dot(&x[t * cols..(t + 1) * cols], &w[r * cols..(r + 1) * cols]);
                assert_eq!(one.to_bits(), all[t * rows + r].to_bits());
            }
        }
    }
}
