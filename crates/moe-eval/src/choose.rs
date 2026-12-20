//! The production sampler of `moe-sample` as a [`Chooser`].
//!
//! The sampler is a pure function of the logits, the sampling settings, a seed and the
//! position: its noise is keyed by seed, position and token, never drawn from a running
//! generator. The same text is therefore written whether a token is computed alone, in a
//! bundle or as an accepted draft, which is what the write-path comparison relies on.

use moe_sample::SamplerParams;

use crate::write::Chooser;

/// Token choice with `moe_sample::sample`.
#[derive(Clone, Debug, PartialEq)]
pub struct SampleChooser {
    params: SamplerParams,
    seed: u64,
}

impl SampleChooser {
    /// Any settings with a fixed seed.
    pub fn new(params: SamplerParams, seed: u64) -> Self {
        SampleChooser { params, seed }
    }

    /// The most likely token, ties broken by the smaller ID (the seed plays no role).
    pub fn greedy() -> Self {
        SampleChooser::new(SamplerParams::greedy(), 0)
    }

    /// The sampling settings the model vendor recommends (temperature 1.0, `min_p` 0.005)
    /// with a fixed seed.
    pub fn vendor(seed: u64) -> Self {
        SampleChooser::new(SamplerParams::default(), seed)
    }

    /// The settings.
    pub fn params(&self) -> &SamplerParams {
        &self.params
    }

    /// The seed.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    fn is_greedy(&self) -> bool {
        self.params.temperature == 0.0 && self.params.logit_bias.is_empty()
    }
}

impl Chooser for SampleChooser {
    fn id(&self) -> String {
        if self.is_greedy() {
            return String::from("greedy");
        }
        let p = &self.params;
        let mut id = format!(
            "sample(T={},top_p={},min_p={}",
            p.temperature, p.top_p, p.min_p
        );
        if p.top_k > 0 {
            id.push_str(&format!(",top_k={}", p.top_k));
        }
        if !p.logit_bias.is_empty() {
            id.push_str(&format!(",bias={}", p.logit_bias.len()));
        }
        id.push_str(&format!(",seed={})", self.seed));
        id
    }

    fn choose(&self, logits: &[f32], position: u64) -> Result<u32, String> {
        moe_sample::sample(logits, &self.params, self.seed, position)
            .map(|choice| choice.token)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::write::Greedy;

    #[test]
    fn greedy_matches_the_plain_maximum() {
        let logits = [0.5f32, 2.0, 2.0, -1.0, 1.5];
        let chooser = SampleChooser::greedy();
        assert_eq!(chooser.id(), "greedy");
        for position in 0..4 {
            assert_eq!(
                chooser.choose(&logits, position),
                Greedy.choose(&logits, position)
            );
        }
    }

    #[test]
    fn sampling_is_a_function_of_seed_and_position() {
        let logits: Vec<f32> = (0..64).map(|i| ((i * 37) % 11) as f32 * 0.3).collect();
        let a = SampleChooser::vendor(7);
        let b = SampleChooser::vendor(7);
        let c = SampleChooser::vendor(8);
        assert_eq!(a.id(), "sample(T=1,top_p=1,min_p=0.005,seed=7)");
        let pick = |s: &SampleChooser| -> Vec<u32> {
            (0..200).map(|p| s.choose(&logits, p).unwrap()).collect()
        };
        assert_eq!(pick(&a), pick(&b));
        assert_ne!(pick(&a), pick(&c));
        // The draws spread over more than one token.
        let mut seen = pick(&a);
        seen.sort_unstable();
        seen.dedup();
        assert!(seen.len() > 3);
    }

    #[test]
    fn bad_rows_are_errors_not_panics() {
        assert!(SampleChooser::vendor(1).choose(&[], 0).is_err());
    }
}
