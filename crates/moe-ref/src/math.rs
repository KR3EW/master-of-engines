//! Scalar building blocks in `f32`. Every sum runs left to right over its operands; nothing here
//! is vectorised by hand, reordered or fused.

/// `Σ a_i · b_i`, summed in index order.
///
/// This and [`add_scaled`] are the two inner loops of the whole forward pass. They are written
/// as plain indexed loops because iterator adaptors are not inlined in unoptimised builds,
/// where `cargo test` runs them billions of times; the arithmetic and its order are the same.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let mut sum = 0f32;
    let mut i = 0;
    while i < a.len() {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// `acc_i ← acc_i + factor · x_i`.
#[inline]
pub fn add_scaled(acc: &mut [f32], factor: f32, x: &[f32]) {
    assert_eq!(acc.len(), x.len());
    let mut i = 0;
    while i < acc.len() {
        acc[i] += factor * x[i];
        i += 1;
    }
}

/// A dense matrix `[rows, cols]` in row-major order; a "linear layer" without bias.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    /// Number of outputs.
    pub rows: usize,
    /// Number of inputs.
    pub cols: usize,
    /// The values, `rows · cols`.
    pub data: Vec<f32>,
}

impl Mat {
    /// Wraps decoded values.
    ///
    /// # Panics
    /// If `data` does not hold `rows · cols` values.
    pub fn new(rows: usize, cols: usize, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), rows * cols);
        Mat { rows, cols, data }
    }

    /// Row `r`.
    #[inline]
    pub fn row(&self, r: usize) -> &[f32] {
        &self.data[r * self.cols..(r + 1) * self.cols]
    }

    /// The product `W x`.
    pub fn mul(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.data
            .chunks_exact(self.cols)
            .map(|row| dot(row, x))
            .collect()
    }
}

/// `1 / (1 + e^-x)`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// `x · σ(x)`.
#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// `ln(1 + e^x)`; linear above 20, where the difference is below `f32` resolution.
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// The feed-forward activation `(max(0, c · tanh(x / c)))²`.
#[inline]
pub fn act(x: f32, clamp: f32) -> f32 {
    let t = (clamp * (x / clamp).tanh()).max(0.0);
    t * t
}

/// `x / sqrt(mean(x²) + ε)`, without gain.
pub fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mean = dot(x, x) / x.len() as f32;
    1.0 / (mean + eps).sqrt()
}

/// `RMSNorm(x; g, ε) = x / sqrt(mean(x²) + ε) ⊙ g`.
pub fn rms_norm(x: &[f32], gain: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), gain.len());
    let scale = rms_scale(x, eps);
    x.iter().zip(gain).map(|(x, g)| x * scale * g).collect()
}

/// `LayerNorm(x; g, b, ε) = (x − mean) / sqrt(var + ε) ⊙ g + b` with the biased variance.
pub fn layer_norm(x: &[f32], gain: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    debug_assert_eq!(x.len(), gain.len());
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().fold(0.0, |sum, v| sum + (v - mean) * (v - mean)) / n;
    let scale = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(gain.iter().zip(bias))
        .map(|(x, (g, b))| (x - mean) * scale * g + b)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hand_values() {
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        let mut acc = [1.0, 2.0];
        add_scaled(&mut acc, 2.0, &[10.0, 20.0]);
        assert_eq!(acc, [21.0, 42.0]);
        let m = Mat::new(2, 3, vec![1.0, 0.0, 2.0, 0.0, 1.0, -1.0]);
        assert_eq!(m.mul(&[1.0, 2.0, 3.0]), [7.0, -1.0]);
        assert_eq!(sigmoid(0.0), 0.5);
        assert_eq!(silu(0.0), 0.0);
        assert!((softplus(0.0) - std::f32::consts::LN_2).abs() < 1e-7);
        assert_eq!(softplus(30.0), 30.0);
        // Activation: zero for non-positive inputs, about x² for small ones, saturates at c².
        assert_eq!(act(-3.0, 16.0), 0.0);
        assert_eq!(act(0.0, 16.0), 0.0);
        assert!((act(0.5, 16.0) - 0.25).abs() < 1e-3);
        assert!((act(1000.0, 16.0) - 256.0).abs() < 1e-3);
        // RMS norm of (3, 4): mean square 12.5.
        let y = rms_norm(&[3.0, 4.0], &[1.0, 2.0], 0.0);
        assert!((y[0] - 3.0 / 12.5f32.sqrt()).abs() < 1e-7);
        assert!((y[1] - 8.0 / 12.5f32.sqrt()).abs() < 1e-6);
        // Layer norm of (1, 3): mean 2, variance 1.
        let y = layer_norm(&[1.0, 3.0], &[1.0, 1.0], &[0.5, 0.5], 0.0);
        assert_eq!(y, [-0.5, 1.5]);
    }
}
