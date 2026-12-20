//! Properties of a model family that are not in `params.json`: what the vendor recommends.
//!
//! [`ModelDesc::from_params`](crate::desc::ModelDesc::from_params) accepts one architecture
//! only, so every description belongs to [`ModelFamily::Mistral5Nano`] today. The family is
//! the place for data that a checkpoint directory does not carry but that the vendor publishes
//! with the model, such as the recommended sampling settings.

use crate::desc::ModelDesc;

/// Sampling settings a vendor recommends for its model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VendorSampling {
    /// Temperature; `0.0` is greedy.
    pub temperature: f32,
    /// Nucleus mass; `1.0` turns the filter off.
    pub top_p: f32,
    /// Keep the `top_k` most likely tokens; `0` turns the filter off.
    pub top_k: u32,
    /// Keep tokens at least `min_p` times as likely as the most likely one; `0.0` turns the
    /// filter off.
    pub min_p: f32,
}

/// A family of models that share an architecture and the vendor's recommendations.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ModelFamily {
    /// Mistral 5 Nano and checkpoints of the same architecture (such as the public tiny test
    /// checkpoint).
    Mistral5Nano,
}

impl ModelFamily {
    /// A short, stable name (`mistral5-nano`).
    pub fn name(self) -> &'static str {
        match self {
            ModelFamily::Mistral5Nano => "mistral5-nano",
        }
    }

    /// The sampling settings the vendor recommends, if it recommends any.
    ///
    /// Mistral 5 Nano: temperature 1.0, top_p 1.0 (off), min_p 0.005, no top_k.
    pub fn recommended_sampling(self) -> Option<VendorSampling> {
        match self {
            ModelFamily::Mistral5Nano => Some(VendorSampling {
                temperature: 1.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.005,
            }),
        }
    }

    /// Where [`ModelFamily::recommended_sampling`] comes from, in words (for logs and
    /// `/health`).
    pub fn sampling_source(self) -> &'static str {
        match self {
            ModelFamily::Mistral5Nano => "vendor recommendation for the mistral5-nano family",
        }
    }
}

impl ModelDesc {
    /// The family the model belongs to.
    pub fn family(&self) -> ModelFamily {
        // `from_params` refuses every other architecture.
        ModelFamily::Mistral5Nano
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mistral5_nano_recommends_the_vendor_values() {
        let family = ModelFamily::Mistral5Nano;
        let sampling = family.recommended_sampling().unwrap();
        assert_eq!(sampling.temperature, 1.0);
        assert_eq!(sampling.top_p, 1.0);
        assert_eq!(sampling.top_k, 0);
        assert_eq!(sampling.min_p, 0.005);
        assert_eq!(family.name(), "mistral5-nano");
        assert!(family.sampling_source().contains("vendor"));
    }
}
