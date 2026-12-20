//! Sampling parameters and the error type.

use std::fmt;

/// Errors of this crate.
#[derive(Debug, Clone, PartialEq)]
pub enum Error {
    /// `temperature` is negative, infinite or NaN.
    InvalidTemperature(f32),
    /// `top_p` is outside `(0, 1]` or NaN.
    InvalidTopP(f32),
    /// `min_p` is outside `[0, 1]` or NaN.
    InvalidMinP(f32),
    /// `logit_bias` is not sorted by strictly ascending token id, or a value is NaN or positive
    /// infinity.
    InvalidLogitBias {
        /// Index of the offending entry.
        index: usize,
    },
    /// A `logit_bias` entry or a candidate names a token outside the vocabulary.
    TokenOutOfRange {
        /// The token id.
        token: u32,
        /// The vocabulary size.
        vocab: usize,
    },
    /// The logit vector is empty or longer than `u32::MAX` entries.
    InvalidVocabulary(usize),
    /// Two slices that must have the same length do not.
    LengthMismatch {
        /// Expected length.
        expected: usize,
        /// Actual length.
        actual: usize,
    },
    /// Every token is banned (bias of negative infinity) or has a NaN logit.
    NoCandidates,
    /// A logit is positive infinity, so the distribution is undefined.
    InfiniteLogit {
        /// A token with an infinite logit.
        token: u32,
    },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTemperature(t) => write!(f, "temperature {t} is not finite and >= 0"),
            Self::InvalidTopP(p) => write!(f, "top_p {p} is not in (0, 1]"),
            Self::InvalidMinP(p) => write!(f, "min_p {p} is not in [0, 1]"),
            Self::InvalidLogitBias { index } => write!(
                f,
                "logit_bias entry {index} is out of order, duplicated, NaN or positive infinity"
            ),
            Self::TokenOutOfRange { token, vocab } => {
                write!(f, "token {token} is outside the vocabulary of {vocab}")
            }
            Self::InvalidVocabulary(n) => write!(f, "vocabulary size {n} is not supported"),
            Self::LengthMismatch { expected, actual } => {
                write!(f, "length mismatch: expected {expected}, got {actual}")
            }
            Self::NoCandidates => write!(f, "no token is left to sample from"),
            Self::InfiniteLogit { token } => write!(f, "logit of token {token} is infinite"),
        }
    }
}

impl std::error::Error for Error {}

/// Result alias of this crate.
pub type Result<T> = std::result::Result<T, Error>;

/// Sampling parameters.
///
/// The filters are applied in a fixed order, documented in [`mod@crate::sample`]:
/// `logit_bias`, `temperature`, `top_k`, `top_p`, `min_p`, then the noisy maximum.
///
/// The default is the recommendation of the model vendor for Mistral 5 Nano:
/// temperature 1.0, `top_p` 1.0 (off), `min_p` 0.005, no `top_k`.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplerParams {
    /// Temperature `T`. `0.0` selects greedy decoding (the largest logit, lowest id on ties).
    pub temperature: f32,
    /// Keep only the `top_k` most likely tokens. `0` turns the filter off.
    pub top_k: u32,
    /// Nucleus mass in `(0, 1]`. `1.0` turns the filter off.
    pub top_p: f32,
    /// Keep tokens whose probability is at least `min_p` times the largest one. `0.0` turns the
    /// filter off.
    pub min_p: f32,
    /// Additive bias per token, sorted by strictly ascending token id. Negative infinity bans a
    /// token. Use [`SamplerParams::with_logit_bias`] to build it from unsorted input.
    pub logit_bias: Vec<(u32, f32)>,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.005,
            logit_bias: Vec::new(),
        }
    }
}

impl SamplerParams {
    /// Greedy decoding: temperature 0, no filters.
    #[must_use]
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            logit_bias: Vec::new(),
        }
    }

    /// Plain temperature sampling without any filter.
    #[must_use]
    pub fn temperature(temperature: f32) -> Self {
        Self {
            temperature,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            logit_bias: Vec::new(),
        }
    }

    /// Replaces the bias list. Entries are sorted by token id; if a token occurs more than once
    /// the last occurrence wins.
    #[must_use]
    pub fn with_logit_bias(mut self, bias: impl IntoIterator<Item = (u32, f32)>) -> Self {
        let mut list: Vec<(usize, u32, f32)> = bias
            .into_iter()
            .enumerate()
            .map(|(i, (t, b))| (i, t, b))
            .collect();
        list.sort_by_key(|&(i, t, _)| (t, std::cmp::Reverse(i)));
        list.dedup_by_key(|&mut (_, t, _)| t);
        self.logit_bias = list.into_iter().map(|(_, t, b)| (t, b)).collect();
        self
    }

    /// Checks every field.
    ///
    /// # Errors
    ///
    /// Returns the first violated constraint.
    pub fn validate(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return Err(Error::InvalidTemperature(self.temperature));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return Err(Error::InvalidTopP(self.top_p));
        }
        if !(self.min_p >= 0.0 && self.min_p <= 1.0) {
            return Err(Error::InvalidMinP(self.min_p));
        }
        for (index, &(token, bias)) in self.logit_bias.iter().enumerate() {
            let ordered = index == 0 || self.logit_bias[index - 1].0 < token;
            if !ordered || bias.is_nan() || bias == f32::INFINITY {
                return Err(Error::InvalidLogitBias { index });
            }
        }
        Ok(())
    }

    /// The bias of `token`, `0.0` if none is set.
    #[must_use]
    pub fn bias_of(&self, token: u32) -> f32 {
        match self.logit_bias.binary_search_by_key(&token, |&(t, _)| t) {
            Ok(i) => self.logit_bias[i].1,
            Err(_) => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_vendor_recommendation() {
        let p = SamplerParams::default();
        assert_eq!(
            (p.temperature, p.top_k, p.top_p, p.min_p),
            (1.0, 0, 1.0, 0.005)
        );
        p.validate().unwrap();
    }

    #[test]
    fn validation_rejects_bad_values() {
        let ok = SamplerParams::default();
        let bad = |f: &dyn Fn(&mut SamplerParams)| {
            let mut p = ok.clone();
            f(&mut p);
            p.validate().is_err()
        };
        assert!(bad(&|p| p.temperature = -1.0));
        assert!(bad(&|p| p.temperature = f32::NAN));
        assert!(bad(&|p| p.temperature = f32::INFINITY));
        assert!(bad(&|p| p.top_p = 0.0));
        assert!(bad(&|p| p.top_p = 1.5));
        assert!(bad(&|p| p.top_p = f32::NAN));
        assert!(bad(&|p| p.min_p = -0.1));
        assert!(bad(&|p| p.min_p = 1.1));
        assert!(bad(&|p| p.logit_bias = vec![(2, 0.0), (1, 0.0)]));
        assert!(bad(&|p| p.logit_bias = vec![(1, 0.0), (1, 0.0)]));
        assert!(bad(&|p| p.logit_bias = vec![(1, f32::NAN)]));
        assert!(bad(&|p| p.logit_bias = vec![(1, f32::INFINITY)]));
    }

    #[test]
    fn with_logit_bias_sorts_and_keeps_last() {
        let p = SamplerParams::default().with_logit_bias([(5, 1.0), (2, -1.0), (5, 3.0)]);
        assert_eq!(p.logit_bias, vec![(2, -1.0), (5, 3.0)]);
        assert_eq!(p.bias_of(5), 3.0);
        assert_eq!(p.bias_of(4), 0.0);
        p.validate().unwrap();
    }
}
