//! The dense trunk: shapes and host data of the GDP mixer and the dense
//! feed-forward, and the scalar twin of their kernels (the same operations
//! in the same order, in `f32`, with the functions of [`crate::mathfn`]). On
//! a device that computes additions and multiplications as IEEE-754 without
//! contraction, the kernels return exactly these bits.

use crate::error::{Error, Result};
use crate::format::{PackedMatrix, RowPlan, dense_reference};
use crate::mathfn::{self, act, exp, rsqrt, sigmoid, silu, softplus};

/// Lanes of the stream read kernel and of its reduction (fixed: part of the
/// summation order).
pub const READ_LS: u32 = 64;
/// Epsilon of the key and query normalisation of the GDP mixer.
pub const GDP_KEY_EPS: f32 = 1e-6;

/// Lanes per workgroup of the GDP state kernel: one per row of a head's state
/// matrix, at least 8 (part of the summation order of its reductions).
pub fn gdp_state_local_size(value_dim: u32) -> u32 {
    value_dim.next_power_of_two().max(8)
}

/// Sizes of the GDP mixers of a model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct GdpShape {
    /// Heads `H`.
    pub heads: u32,
    /// Key and query width per head `Dk`.
    pub key_dim: u32,
    /// Value width per head `Dv`.
    pub value_dim: u32,
    /// Householder steps per token `J`.
    pub steps: u32,
    /// Convolution kernel size `K`.
    pub taps: u32,
}

impl GdpShape {
    /// Mistral 5 Nano.
    pub const NANO: GdpShape = GdpShape {
        heads: 24,
        key_dim: 128,
        value_dim: 64,
        steps: 3,
        taps: 4,
    };

    /// Length of the query projection, `H * Dk`.
    pub fn q_len(&self) -> u32 {
        self.heads * self.key_dim
    }
    /// Length of the key projection, `H * J * Dk`.
    pub fn k_len(&self) -> u32 {
        self.heads * self.steps * self.key_dim
    }
    /// Length of the value projection, `H * J * Dv`.
    pub fn v_len(&self) -> u32 {
        self.heads * self.steps * self.value_dim
    }
    /// Convolution channels `C`.
    pub fn channels(&self) -> u32 {
        self.q_len() + self.k_len() + self.v_len()
    }
    /// Length of the read-out, `H * Dv`.
    pub fn gate_len(&self) -> u32 {
        self.heads * self.value_dim
    }
    /// Rows of the stacked input projection
    /// `[wq | wk | wv | wo_gate | w_decay | w_beta]`.
    pub fn proj_rows(&self) -> u32 {
        self.channels() + self.gate_len() + self.heads + self.heads * self.steps
    }
    /// Values of the state matrices of one layer.
    pub fn z_len(&self) -> u32 {
        self.heads * self.value_dim * self.key_dim
    }
    /// Values of the convolution window of one layer.
    pub fn window_len(&self) -> u32 {
        self.channels() * (self.taps - 1)
    }
    /// Words one layer occupies in a slot (both parts padded to 4 words).
    pub fn layer_words(&self) -> u32 {
        self.z_len().next_multiple_of(4) + self.window_len().next_multiple_of(4)
    }

    /// Checks the sizes the kernels support.
    pub fn check(&self) -> Result<()> {
        let ok = self.heads > 0
            && self.key_dim > 0
            && self.key_dim.is_multiple_of(4)
            && self.value_dim > 0
            && self.value_dim.is_multiple_of(4)
            && self.value_dim <= 256
            && (1..=8).contains(&self.steps)
            && (2..=8).contains(&self.taps);
        if ok {
            Ok(())
        } else {
            Err(Error::Plan(format!("unsupported GDP shape {self:?}")))
        }
    }
}

/// The small tensors of one GDP mixer as the kernels read them.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpParams {
    /// `sigmoid(read_logit)` per stream.
    pub read_factors: Vec<f32>,
    /// Gain of the input norm, `d`.
    pub norm_gain: Vec<f32>,
    /// Convolution taps `[C, K]`, rows in channel order `q | k | v`, oldest
    /// tap first (the stored order).
    pub taps: Vec<f32>,
    /// `-exp(A_log)` per head.
    pub neg_exp_a: Vec<f32>,
    /// `dt_bias` per head.
    pub dt_bias: Vec<f32>,
    /// `o_norm` gain, `H * Dv`.
    pub out_gain: Vec<f32>,
    /// `1 - max_forget * sigmoid(-retention_logit)` per stream.
    pub keep: Vec<f32>,
    /// `2 * sigmoid(write_logit)` per stream.
    pub write: Vec<f32>,
}

/// The stream factors of a connection from its logits, computed with the
/// deterministic functions: `(read, write, keep)`.
pub fn stream_factors(
    read_logit: &[f32],
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    (
        read_logit.iter().map(|r| mathfn::sigmoid(*r)).collect(),
        write_logit
            .iter()
            .map(|w| 2.0 * mathfn::sigmoid(*w))
            .collect(),
        retention_logit
            .iter()
            .map(|k| 1.0 - max_forget * mathfn::sigmoid(-*k))
            .collect(),
    )
}

/// `-exp(A_log)` per head, computed with the deterministic `exp`.
pub fn neg_exp(a_log: &[f32]) -> Vec<f32> {
    a_log.iter().map(|a| -mathfn::exp(*a)).collect()
}

/// State of one GDP layer in the layout of the model specification: `z` is
/// `[H, Dv, Dk]`, `window` is `[K - 1, C]` with the oldest row first.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpLayerData {
    /// The state matrices.
    pub z: Vec<f32>,
    /// The convolution window.
    pub window: Vec<f32>,
}

impl GdpLayerData {
    /// The state before the first token: all zeros.
    pub fn zero(shape: &GdpShape) -> GdpLayerData {
        GdpLayerData {
            z: vec![0.0; shape.z_len() as usize],
            window: vec![0.0; shape.window_len() as usize],
        }
    }
}

/// The small tensors of a dense feed-forward as the kernels read them.
#[derive(Debug, Clone, PartialEq)]
pub struct FfnParams {
    /// `sigmoid(read_logit)` per stream.
    pub read_factors: Vec<f32>,
    /// Gain of the input norm, `d`.
    pub norm_gain: Vec<f32>,
    /// `1 - max_forget * sigmoid(-retention_logit)` per stream.
    pub keep: Vec<f32>,
    /// `2 * sigmoid(write_logit)` per stream.
    pub write: Vec<f32>,
}

/// Host data of a GDP mixer.
#[derive(Debug, Clone, PartialEq)]
pub struct GdpHost {
    /// `[wq | wk | wv | wo_gate | w_decay | w_beta]` stacked along the rows.
    pub proj: PackedMatrix,
    /// `wo`.
    pub wo: PackedMatrix,
    /// The small tensors.
    pub params: GdpParams,
}

/// Host data of a dense feed-forward.
#[derive(Debug, Clone, PartialEq)]
pub struct FfnHost {
    /// `w1`.
    pub w1: PackedMatrix,
    /// `w2`.
    pub w2: PackedMatrix,
    /// The small tensors.
    pub params: FfnParams,
}

/// Host data of one sublayer.
// A model holds a few dozen of these; boxing would only add an indirection.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq)]
pub enum HostSublayer {
    /// GDP mixer.
    Gdp(GdpHost),
    /// Dense feed-forward.
    Dense(FfnHost),
}

/// Plan parameters per kind of matrix. `local_size` and `group_rows` are
/// part of the summation order and therefore fixed per kernel; grid width,
/// stagger and read-ahead change no bit and are what a tuner may vary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrunkPlans {
    /// Matrices with `d` columns: GDP input projections and `w1`.
    pub input: RowPlan,
    /// GDP output projection (`H * Dv` columns).
    pub wo: RowPlan,
    /// `w2` of the dense feed-forward (`F` columns).
    pub w2: RowPlan,
}

impl Default for TrunkPlans {
    fn default() -> Self {
        TrunkPlans {
            input: RowPlan::WIDE,
            wo: RowPlan {
                local_size: 64,
                group_rows: 2,
                grid_width: 8,
                stagger: 0,
                ahead: 1,
            },
            w2: RowPlan::WIDE,
        }
    }
}

/// Host data of a run of trunk sublayers.
#[derive(Debug, Clone, PartialEq)]
pub struct TrunkModel {
    /// Model width `d`.
    pub d: u32,
    /// Residual streams `S`.
    pub streams: u32,
    /// RMSNorm epsilon.
    pub eps: f32,
    /// Activation clamp of the feed-forward.
    pub clamp: f32,
    /// Sizes of the GDP mixers, if there are any.
    pub gdp: Option<GdpShape>,
    /// The sublayers in order.
    pub sublayers: Vec<HostSublayer>,
    /// Plan parameters.
    pub plans: TrunkPlans,
}

impl TrunkModel {
    /// Number of GDP mixers.
    pub fn gdp_layers(&self) -> u32 {
        self.sublayers
            .iter()
            .filter(|s| matches!(s, HostSublayer::Gdp(_)))
            .count() as u32
    }

    /// Widest inner feed-forward width (0 without a feed-forward).
    pub fn max_hidden(&self) -> u32 {
        self.sublayers
            .iter()
            .map(|s| match s {
                HostSublayer::Dense(f) => f.w1.rows,
                HostSublayer::Gdp(_) => 0,
            })
            .max()
            .unwrap_or(0)
    }

    /// The state of a new conversation: zeros for every GDP mixer.
    pub fn zero_state(&self) -> Vec<GdpLayerData> {
        match &self.gdp {
            Some(shape) => (0..self.gdp_layers())
                .map(|_| GdpLayerData::zero(shape))
                .collect(),
            None => Vec::new(),
        }
    }
}

/// Reduces per-lane partial sums the way the kernels do: lane `l` adds lane
/// `l + s` for `s = n/2, n/4, ..., 1`. `part.len()` is a power of two.
pub fn tree_sum(part: &mut [f32]) -> f32 {
    let mut s = part.len() / 2;
    while s > 0 {
        for l in 0..s {
            part[l] += part[l + s];
        }
        s /= 2;
    }
    part[0]
}

/// Stream read: `RMSNorm(sum_s factor_s * X[s]; gain, eps)`. `streams` holds
/// `factors.len()` vectors of width `d`.
pub fn read_ref(streams: &[f32], d: usize, factors: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    let ls = READ_LS as usize;
    let mut mix = vec![0f32; d];
    let mut part = vec![0f32; ls];
    for (lane, p) in part.iter_mut().enumerate() {
        let mut acc = 0f32;
        let mut i = lane;
        while i < d {
            let mut m = 0f32;
            for (s, f) in factors.iter().enumerate() {
                m += f * streams[s * d + i];
            }
            mix[i] = m;
            acc += m * m;
            i += ls;
        }
        *p = acc;
    }
    let total = tree_sum(&mut part);
    let scale = rsqrt(total * (1.0 / d as f32) + eps);
    mix.iter().zip(gain).map(|(m, g)| (m * scale) * g).collect()
}

/// Stream write: `X[s] <- keep_s * X[s] + gain_s * u`.
pub fn write_ref(streams: &mut [f32], keep: &[f32], gain: &[f32], update: &[f32]) {
    let d = update.len();
    for (s, stream) in streams.chunks_exact_mut(d).enumerate() {
        for (x, u) in stream.iter_mut().zip(update) {
            *x = keep[s] * *x + gain[s] * u;
        }
    }
}

/// Convolution epilogue of the input projections. `raw` holds the products
/// of one row (`proj_rows` values); the first `C` are replaced by
/// `silu(conv)` in the result, and `window` (`[K - 1, C]`, oldest first)
/// moves on by one token.
pub fn conv_ref(shape: &GdpShape, taps: &[f32], raw: &[f32], window: &mut [f32]) -> Vec<f32> {
    let (c, k) = (shape.channels() as usize, shape.taps as usize);
    let mut out = raw.to_vec();
    for ch in 0..c {
        let mut sum = 0f32;
        for j in 0..k - 1 {
            sum += taps[ch * k + j] * window[j * c + ch];
        }
        sum += taps[ch * k + k - 1] * raw[ch];
        out[ch] = silu(sum);
    }
    window.copy_within(c.., 0);
    window[(k - 2) * c..].copy_from_slice(&raw[..c]);
    out
}

/// State step of one row: norms, decay, Householder steps, read-out, gate
/// and per-head norm. `proj` is the output of [`conv_ref`]; `z` is updated
/// in place. Returns the `H * Dv` inputs of the output projection.
pub fn gdp_state_ref(
    shape: &GdpShape,
    eps: f32,
    p: &GdpParams,
    proj: &[f32],
    z: &mut [f32],
) -> Vec<f32> {
    let (heads, dk, dv, nj) = (
        shape.heads as usize,
        shape.key_dim as usize,
        shape.value_dim as usize,
        shape.steps as usize,
    );
    let ls = gdp_state_local_size(shape.value_dim) as usize;
    let c = shape.channels() as usize;
    let off_k = heads * dk;
    let off_v = heads * dk * (1 + nj);
    let off_gate = c;
    let off_decay = c + heads * dv;
    let off_beta = off_decay + heads;
    let inv_dv = 1.0 / dv as f32;
    let inv_sqrt_dk = 1.0 / (dk as f32).sqrt();
    let sum_sq = |base: usize| -> f32 {
        let mut part = vec![0f32; ls];
        for (lane, slot) in part.iter_mut().enumerate() {
            let mut a = 0f32;
            let mut i = lane;
            while i < dk {
                let v = proj[base + i];
                a += v * v;
                i += ls;
            }
            *slot = a;
        }
        tree_sum(&mut part)
    };
    let mut out = vec![0f32; heads * dv];
    for h in 0..heads {
        let qb = h * dk;
        let kb = off_k + h * nj * dk;
        let nk: Vec<f32> = (0..nj)
            .map(|j| rsqrt(sum_sq(kb + j * dk) + GDP_KEY_EPS))
            .collect();
        let nq = rsqrt(sum_sq(qb) + GDP_KEY_EPS) * inv_sqrt_dk;
        let gamma = exp(p.neg_exp_a[h] * softplus(proj[off_decay + h] + p.dt_bias[h]));
        let mut gated = vec![0f32; ls];
        let mut new_row = vec![0f32; dk];
        for r in 0..dv {
            let row = &mut z[(h * dv + r) * dk..(h * dv + r + 1) * dk];
            let mut coef = vec![0f32; nj];
            for sweep in 0..=nj {
                let mut a4 = [0f32; 4];
                for (i, old) in row.iter().enumerate() {
                    let mut zv = gamma * old;
                    for j in 0..sweep {
                        let kh = proj[kb + j * dk + i] * nk[j];
                        zv += coef[j] * kh;
                    }
                    if sweep < nj {
                        let kh = proj[kb + sweep * dk + i] * nk[sweep];
                        a4[i % 4] += zv * kh;
                    } else {
                        new_row[i] = zv;
                        let qh = proj[qb + i] * nq;
                        a4[i % 4] += zv * qh;
                    }
                }
                let dot = (a4[0] + a4[1]) + (a4[2] + a4[3]);
                if sweep < nj {
                    let beta = sigmoid(proj[off_beta + h * nj + sweep]);
                    coef[sweep] = beta * (proj[off_v + (h * nj + sweep) * dv + r] - dot);
                } else {
                    gated[r] = dot * silu(proj[off_gate + h * dv + r]);
                }
            }
            row.copy_from_slice(&new_row);
        }
        let mut part: Vec<f32> = gated.iter().map(|g| g * g).collect();
        let scale = rsqrt(tree_sum(&mut part) * inv_dv + eps);
        for r in 0..dv {
            out[h * dv + r] = (gated[r] * scale) * p.out_gain[h * dv + r];
        }
    }
    out
}

/// What a sublayer computed for one row besides the new streams.
#[derive(Debug, Clone, PartialEq)]
pub struct SublayerTrace {
    /// The normed stream read that fed the sublayer.
    pub read: Vec<f32>,
    /// The sublayer output before the write.
    pub update: Vec<f32>,
    /// GDP: outputs of the input projections after the convolution epilogue.
    pub proj: Vec<f32>,
    /// GDP: gated, normed read-out (input of the output projection).
    pub gated: Vec<f32>,
    /// Dense feed-forward: inner values after the activation.
    pub hidden: Vec<f32>,
}

/// One GDP mixer sublayer for one row: updates `streams` and `state`.
pub fn gdp_ref(
    model: &TrunkModel,
    host: &GdpHost,
    shape: &GdpShape,
    streams: &mut [f32],
    state: &mut GdpLayerData,
) -> SublayerTrace {
    let p = &host.params;
    let read = read_ref(
        streams,
        model.d as usize,
        &p.read_factors,
        &p.norm_gain,
        model.eps,
    );
    let raw = dense_reference(&host.proj, model.plans.input, &read, 1).values;
    let proj = conv_ref(shape, &p.taps, &raw, &mut state.window);
    let gated = gdp_state_ref(shape, model.eps, p, &proj, &mut state.z);
    let update = dense_reference(&host.wo, model.plans.wo, &gated, 1).values;
    write_ref(streams, &p.keep, &p.write, &update);
    SublayerTrace {
        read,
        update,
        proj,
        gated,
        hidden: Vec::new(),
    }
}

/// One dense feed-forward sublayer for one row: updates `streams`.
pub fn ffn_ref(model: &TrunkModel, host: &FfnHost, streams: &mut [f32]) -> SublayerTrace {
    let p = &host.params;
    let read = read_ref(
        streams,
        model.d as usize,
        &p.read_factors,
        &p.norm_gain,
        model.eps,
    );
    let inv = 1.0 / model.clamp;
    let hidden: Vec<f32> = dense_reference(&host.w1, model.plans.input, &read, 1)
        .values
        .into_iter()
        .map(|x| act(x, model.clamp, inv))
        .collect();
    let update = dense_reference(&host.w2, model.plans.w2, &hidden, 1).values;
    write_ref(streams, &p.keep, &p.write, &update);
    SublayerTrace {
        read,
        update,
        proj: Vec::new(),
        gated: Vec::new(),
        hidden,
    }
}

/// All sublayers of the model for one row. `state` holds one entry per GDP
/// mixer in model order.
pub fn forward_ref(
    model: &TrunkModel,
    streams: &mut [f32],
    state: &mut [GdpLayerData],
) -> Vec<SublayerTrace> {
    let mut layer = 0;
    let mut traces = Vec::with_capacity(model.sublayers.len());
    for sub in &model.sublayers {
        match sub {
            HostSublayer::Gdp(host) => {
                let shape = model
                    .gdp
                    .as_ref()
                    .expect("a model with GDP mixers has a shape");
                traces.push(gdp_ref(model, host, shape, streams, &mut state[layer]));
                layer += 1;
            }
            HostSublayer::Dense(host) => traces.push(ffn_ref(model, host, streams)),
        }
    }
    traces
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_sum_adds_everything() {
        let mut p: Vec<f32> = (1..=8).map(|v| v as f32).collect();
        assert_eq!(tree_sum(&mut p), 36.0);
    }

    #[test]
    fn read_matches_the_plain_formula() {
        let d = 96;
        let streams: Vec<f32> = (0..3 * d)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 25.0)
            .collect();
        let factors = [0.3f32, 0.5, 0.7];
        let gain: Vec<f32> = (0..d).map(|i| 1.0 + i as f32 / 200.0).collect();
        let got = read_ref(&streams, d, &factors, &gain, 1e-5);
        let mut mix = vec![0f64; d];
        for (s, f) in factors.iter().enumerate() {
            for i in 0..d {
                mix[i] += f64::from(*f) * f64::from(streams[s * d + i]);
            }
        }
        let mean = mix.iter().map(|m| m * m).sum::<f64>() / d as f64;
        for i in 0..d {
            let want = mix[i] / (mean + 1e-5).sqrt() * f64::from(gain[i]);
            assert!((f64::from(got[i]) - want).abs() < 1e-5 * want.abs().max(1.0));
        }
    }

    #[test]
    fn state_step_matches_the_plain_formula() {
        // The state step as the model specification states it, in f64.
        let shape = GdpShape {
            heads: 2,
            key_dim: 16,
            value_dim: 8,
            steps: 3,
            taps: 4,
        };
        let (h_n, dk, dv, nj) = (2usize, 16usize, 8usize, 3usize);
        let c = shape.channels() as usize;
        let n = shape.proj_rows() as usize;
        let proj: Vec<f32> = (0..n)
            .map(|i| ((i * 73 % 257) as f32 - 128.0) / 90.0)
            .collect();
        let p = GdpParams {
            read_factors: vec![],
            norm_gain: vec![],
            taps: vec![],
            neg_exp_a: vec![-0.8, -1.3],
            dt_bias: vec![0.1, -0.2],
            out_gain: (0..h_n * dv).map(|i| 0.5 + i as f32 / 16.0).collect(),
            keep: vec![],
            write: vec![],
        };
        let z0: Vec<f32> = (0..h_n * dv * dk)
            .map(|i| ((i * 31 % 113) as f32 - 56.0) / 70.0)
            .collect();
        let mut z = z0.clone();
        let got = gdp_state_ref(&shape, 1e-5, &p, &proj, &mut z);

        let f = |i: usize| f64::from(proj[i]);
        let sig = |x: f64| 1.0 / (1.0 + (-x).exp());
        for h in 0..h_n {
            let gamma = (f64::from(p.neg_exp_a[h])
                * (f(c + h_n * dv + h) + f64::from(p.dt_bias[h]))
                    .exp()
                    .ln_1p())
            .exp();
            let mut zh: Vec<f64> = z0[h * dv * dk..(h + 1) * dv * dk]
                .iter()
                .map(|v| gamma * f64::from(*v))
                .collect();
            for j in 0..nj {
                let kb = h_n * dk + (h * nj + j) * dk;
                let norm = ((0..dk).map(|i| f(kb + i) * f(kb + i)).sum::<f64>() + 1e-6).sqrt();
                let beta = sig(f(c + h_n * dv + h_n + h * nj + j));
                for r in 0..dv {
                    let dot: f64 = (0..dk).map(|i| zh[r * dk + i] * f(kb + i) / norm).sum();
                    let e = f(h_n * dk * (1 + nj) + (h * nj + j) * dv + r) - dot;
                    for i in 0..dk {
                        zh[r * dk + i] += beta * e * f(kb + i) / norm;
                    }
                }
            }
            let qb = h * dk;
            let qn = ((0..dk).map(|i| f(qb + i) * f(qb + i)).sum::<f64>() + 1e-6).sqrt();
            let y: Vec<f64> = (0..dv)
                .map(|r| {
                    let o: f64 = (0..dk)
                        .map(|i| zh[r * dk + i] * f(qb + i) / qn / (dk as f64).sqrt())
                        .sum();
                    let g = f(c + h * dv + r);
                    o * g * sig(g)
                })
                .collect();
            let rms = (y.iter().map(|v| v * v).sum::<f64>() / dv as f64 + 1e-5).sqrt();
            for r in 0..dv {
                let want = y[r] / rms * f64::from(p.out_gain[h * dv + r]);
                let have = f64::from(got[h * dv + r]);
                assert!(
                    (have - want).abs() < 2e-5 * want.abs().max(0.1),
                    "{have} {want}"
                );
            }
            for (i, want) in zh.iter().enumerate() {
                let have = f64::from(z[h * dv * dk + i]);
                assert!(
                    (have - want).abs() < 2e-5 * want.abs().max(0.1),
                    "{have} {want}"
                );
            }
        }
    }

    #[test]
    fn convolution_shifts_the_window() {
        let shape = GdpShape {
            heads: 1,
            key_dim: 4,
            value_dim: 4,
            steps: 1,
            taps: 4,
        };
        let c = shape.channels() as usize;
        let n = shape.proj_rows() as usize;
        let taps: Vec<f32> = (0..c * 4).map(|i| 0.1 * (1 + i % 4) as f32).collect();
        let mut window: Vec<f32> = (0..3 * c).map(|i| i as f32).collect();
        let raw: Vec<f32> = (0..n).map(|i| 100.0 + i as f32).collect();
        let before = window.clone();
        let out = conv_ref(&shape, &taps, &raw, &mut window);
        // Channel 1: taps 0.1, 0.2, 0.3 on the window rows 0, 1, 2 and 0.4 on the new value.
        let want = 0.1 * before[1] + 0.2 * before[c + 1] + 0.3 * before[2 * c + 1] + 0.4 * raw[1];
        assert!((out[1] - silu(want)).abs() < 1e-6);
        assert_eq!(out[c..], raw[c..]);
        assert_eq!(window[..2 * c], before[c..]);
        assert_eq!(window[2 * c..], raw[..c]);
    }
}
