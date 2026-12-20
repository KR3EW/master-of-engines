//! Sparse multi-query attention with indexer: the layer shape and the scalar
//! twin of the attention kernels, in their order of operations (64 lanes
//! with a pairwise tree for the norms, four interleaved partial sums for dot
//! products, chunks of 64 selected records added in order).

use crate::format::{PackedMatrix, RowPlan, dense_reference};
use crate::mathfn;

/// Sizes of a sparse-attention layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AttnShape {
    /// Model width `d`.
    pub dim: u32,
    /// Query heads `A` (at most 16).
    pub heads: u32,
    /// Head width `Da` (a multiple of 256).
    pub head_dim: u32,
    /// Indexer heads `I` (a multiple of 4, at most 8).
    pub idx_heads: u32,
    /// Indexer head width `Di` (a multiple of 4).
    pub idx_dim: u32,
    /// Positions the indexer keeps (a multiple of 64).
    pub topk: u32,
    /// Epsilon of the indexer LayerNorms.
    pub idx_eps: f32,
}

impl AttnShape {
    /// The shape of Mistral 5 Nano.
    pub const NANO: AttnShape = AttnShape {
        dim: 3072,
        heads: 16,
        head_dim: 256,
        idx_heads: 4,
        idx_dim: 128,
        topk: 2048,
        idx_eps: 1e-6,
    };

    /// `1 / sqrt(Da)`.
    pub fn inv_root(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }

    /// `(I * Di)^(-1/2)`.
    pub fn omega_scale(&self) -> f32 {
        1.0 / ((self.idx_heads * self.idx_dim) as f32).sqrt()
    }
}

/// The matrices and norms of one attention layer as the kernels read them.
#[derive(Debug, Clone, Copy)]
pub struct AttnMatrices<'a> {
    /// `[wq; wk; wv]`, `(A + 2) * Da` rows of `d`.
    pub qkv: &'a PackedMatrix,
    /// `[indexer.wk; indexer.weights_proj]`, `Di + I` rows of `d`.
    pub idx_kw: &'a PackedMatrix,
    /// `indexer.wq_b`, `I * Di` rows of `d`.
    pub idx_q: &'a PackedMatrix,
    /// `wo`, `d` rows of `A * Da`.
    pub wo: &'a PackedMatrix,
    /// `q_input_norm` gain and bias (`d` each), then `k_norm` gain and bias
    /// (`Di` each).
    pub norms: &'a [f32],
}

/// Unsigned key with the order of the scores; `-0` and `+0` get the same key.
pub fn sortable_key(score: f32) -> u32 {
    let b = if score == 0.0 { 0 } else { score.to_bits() };
    if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// The selection the kernels compute, on the host: the `topk` positions
/// with the largest scores (lower position first among equal scores), in
/// ascending order. `-0` counts as `+0`. All positions if there are no more
/// than `topk`.
pub fn select_reference(scores: &[f32], topk: usize) -> Vec<u32> {
    if scores.len() <= topk {
        return (0..scores.len() as u32).collect();
    }
    let mut order: Vec<u32> = (0..scores.len() as u32).collect();
    let key = |i: u32| sortable_key(scores[i as usize]);
    order.sort_by(|a, b| key(*b).cmp(&key(*a)).then(a.cmp(b)));
    order.truncate(topk);
    order.sort_unstable();
    order
}

/// Sum of 64 partial sums by the pairwise tree of the kernels.
fn tree64(p: &mut [f32; 64]) -> f32 {
    let mut st = 32;
    while st > 0 {
        for l in 0..st {
            p[l] += p[l + st];
        }
        st /= 2;
    }
    p[0]
}

/// LayerNorm in the order of the kernels.
pub fn layer_norm_ref(x: &[f32], gain: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let inv_n = 1.0 / x.len() as f32;
    let mut p = [0f32; 64];
    for (i, v) in x.iter().enumerate() {
        p[i % 64] += v;
    }
    let mean = tree64(&mut p) * inv_n;
    let mut p = [0f32; 64];
    for (i, v) in x.iter().enumerate() {
        let d = v - mean;
        p[i % 64] += d * d;
    }
    let var = tree64(&mut p) * inv_n;
    let scale = mathfn::rsqrt(var + eps);
    x.iter()
        .zip(gain.iter().zip(bias))
        .map(|(v, (g, b))| (v - mean) * scale * g + b)
        .collect()
}

/// Dot product with four interleaved partial sums, `(s0 + s1) + (s2 + s3)`.
pub fn dot4(a: &[f32], b: &[f32]) -> f32 {
    let mut t = [0f32; 4];
    for (x, y) in a.as_chunks::<4>().0.iter().zip(b.as_chunks::<4>().0) {
        for i in 0..4 {
            t[i] += x[i] * y[i];
        }
    }
    (t[0] + t[1]) + (t[2] + t[3])
}

/// Indexer score of one key in the order of the kernel.
pub fn score_ref(qi: &[f32], omega: &[f32], key: &[f32]) -> f32 {
    let di = key.len();
    let mut score = 0f32;
    for (h, w) in omega.iter().enumerate() {
        score += w * dot4(&qi[h * di..(h + 1) * di], key).max(0.0);
    }
    if score == 0.0 { 0.0 } else { score }
}

/// Attention over the selected records in the order of the kernels:
/// `keys` and `values` hold the selected rows in ascending position.
pub fn mix_ref(shape: &AttnShape, q: &[f32], keys: &[f32], values: &[f32]) -> Vec<f32> {
    let (ah, da) = (shape.heads as usize, shape.head_dim as usize);
    let j = keys.len() / da;
    let inv_root = shape.inv_root();
    let nb = j.div_ceil(64);
    let mut out = vec![0f32; ah * da];
    for h in 0..ah {
        let qh = &q[h * da..(h + 1) * da];
        let mut peaks = Vec::with_capacity(nb);
        let mut sums = Vec::with_capacity(nb);
        let mut parts: Vec<Vec<f32>> = Vec::with_capacity(nb);
        for b in 0..nb {
            let cnt = 64.min(j - b * 64);
            let logits: Vec<f32> = (0..cnt)
                .map(|i| dot4(qh, &keys[(b * 64 + i) * da..][..da]) * inv_root)
                .collect();
            let peak = logits.iter().copied().fold(-3.0e38f32, f32::max);
            let mut w = [0f32; 64];
            for (i, l) in logits.iter().enumerate() {
                w[i] = mathfn::exp(l - peak);
            }
            let mut tree = w;
            let sum = tree64(&mut tree);
            let mut part = vec![0f32; da];
            for (i, wi) in w.iter().enumerate().take(cnt) {
                let v = &values[(b * 64 + i) * da..][..da];
                for (p, x) in part.iter_mut().zip(v) {
                    *p += wi * x;
                }
            }
            peaks.push(peak);
            sums.push(sum);
            parts.push(part);
        }
        let peak = peaks.iter().copied().fold(-3.0e38f32, f32::max);
        let mut num = vec![0f32; da];
        let mut den = 0f32;
        for b in 0..nb {
            let f = mathfn::exp(peaks[b] - peak);
            for (n, p) in num.iter_mut().zip(&parts[b]) {
                *n += f * p;
            }
            den += f * sums[b];
        }
        let rc = mathfn::recip(den);
        for (o, n) in out[h * da..(h + 1) * da].iter_mut().zip(&num) {
            *o = n * rc;
        }
    }
    out
}

/// What the reference computes for one row.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RefRow {
    /// Sublayer output (`d`).
    pub m: Vec<f32>,
    /// Attention output before the output projection (`A * Da`).
    pub mixed: Vec<f32>,
    /// Key of this token.
    pub k: Vec<f32>,
    /// Value of this token.
    pub v: Vec<f32>,
    /// Indexer key of this token.
    pub ki: Vec<f32>,
    /// Positions attended over, ascending.
    pub selection: Vec<u32>,
    /// Indexer scores of all positions (empty if nothing had to be selected).
    pub scores: Vec<f32>,
}

/// The sublayer for one row on the host, in the order of the kernels.
/// `ctx_k`, `ctx_v`, `ctx_ki` hold the rows of the earlier positions.
pub fn reference(
    w: &AttnMatrices<'_>,
    shape: &AttnShape,
    plan: RowPlan,
    a: &[f32],
    ctx_k: &[f32],
    ctx_v: &[f32],
    ctx_ki: &[f32],
) -> RefRow {
    let (d, ah, da) = (
        shape.dim as usize,
        shape.heads as usize,
        shape.head_dim as usize,
    );
    let (ih, di) = (shape.idx_heads as usize, shape.idx_dim as usize);
    let topk = shape.topk as usize;
    let p1 = dense_reference(w.qkv, plan, a, 1).values;
    let q = &p1[..ah * da];
    let k = p1[ah * da..(ah + 1) * da].to_vec();
    let v = p1[(ah + 1) * da..].to_vec();
    let p2 = dense_reference(w.idx_kw, plan, a, 1).values;
    let nw = w.norms;
    let ki = layer_norm_ref(
        &p2[..di],
        &nw[2 * d..2 * d + di],
        &nw[2 * d + di..],
        shape.idx_eps,
    );
    let before = ctx_k.len() / da;
    let n = before + 1;
    let key_of = |s: usize| {
        if s < before {
            &ctx_ki[s * di..(s + 1) * di]
        } else {
            &ki[..]
        }
    };
    let mut scores = Vec::new();
    let selection: Vec<u32> = if n <= topk {
        (0..n as u32).collect()
    } else {
        let xq = layer_norm_ref(a, &nw[..d], &nw[d..2 * d], shape.idx_eps);
        let qi = dense_reference(w.idx_q, plan, &xq, 1).values;
        let scale = shape.omega_scale();
        let omega: Vec<f32> = p2[di..di + ih].iter().map(|x| x * scale).collect();
        scores = (0..n).map(|s| score_ref(&qi, &omega, key_of(s))).collect();
        select_reference(&scores, topk)
    };
    let mut keys = Vec::with_capacity(selection.len() * da);
    let mut values = Vec::with_capacity(selection.len() * da);
    for s in &selection {
        let s = *s as usize;
        if s < before {
            keys.extend_from_slice(&ctx_k[s * da..(s + 1) * da]);
            values.extend_from_slice(&ctx_v[s * da..(s + 1) * da]);
        } else {
            keys.extend_from_slice(&k);
            values.extend_from_slice(&v);
        }
    }
    let mixed = mix_ref(shape, q, &keys, &values);
    let m = dense_reference(w.wo, plan, &mixed, 1).values;
    RefRow {
        m,
        mixed,
        k,
        v,
        ki,
        selection,
        scores,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_blocks_agree_with_plain_formulas() {
        let x: Vec<f32> = (0..128)
            .map(|i| ((i * 37 % 19) as f32 - 9.0) * 0.25)
            .collect();
        let g = vec![1.5f32; 128];
        let b = vec![0.25f32; 128];
        let y = layer_norm_ref(&x, &g, &b, 1e-6);
        let mean = x.iter().sum::<f32>() / 128.0;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 128.0;
        for (yi, xi) in y.iter().zip(&x) {
            let want = (xi - mean) / (var + 1e-6).sqrt() * 1.5 + 0.25;
            assert!((yi - want).abs() < 1e-5, "{yi} {want}");
        }
        // One head, three records: softmax-weighted mean of the values.
        let shape = AttnShape {
            heads: 1,
            ..AttnShape::NANO
        };
        let q: Vec<f32> = (0..256).map(|i| (i % 7) as f32 * 0.1).collect();
        let keys: Vec<f32> = (0..768)
            .map(|i| ((i * 13) % 11) as f32 * 0.05 - 0.2)
            .collect();
        let values: Vec<f32> = (0..768).map(|i| (i % 5) as f32).collect();
        let out = mix_ref(&shape, &q, &keys, &values);
        let logits: Vec<f32> = (0..3)
            .map(|j| {
                q.iter()
                    .zip(&keys[j * 256..])
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    / 16.0
            })
            .collect();
        let z: f32 = logits.iter().map(|l| l.exp()).sum();
        for e in 0..256 {
            let want: f32 = (0..3)
                .map(|j| logits[j].exp() / z * values[j * 256 + e])
                .sum();
            assert!((out[e] - want).abs() < 1e-4, "{} {want}", out[e]);
        }
        assert_eq!(score_ref(&[1.0; 8], &[-1.0, 1.0], &[0.0; 4]).to_bits(), 0);
    }
}
