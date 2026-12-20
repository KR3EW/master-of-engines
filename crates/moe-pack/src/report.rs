//! Error measures of a packed tensor and of a whole recipe.

use moe_format::mistral::Group;
use serde::Serialize;

use crate::digest::Digest;
use crate::format::PackFormat;
use crate::recipe::TensorClass;

/// Deviation of packed values from reference values, accumulated over elements.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct ErrorStats {
    /// Number of elements compared.
    pub elements: u64,
    /// Sum of squared differences.
    pub sum_sq_error: f64,
    /// Sum of squared reference values.
    pub sum_sq_reference: f64,
    /// Largest absolute difference.
    pub max_abs_error: f64,
    /// Number of elements whose value changed at all.
    pub changed: u64,
}

impl ErrorStats {
    /// Adds the comparison of `packed` against `reference` (equal lengths).
    pub fn accumulate(&mut self, reference: &[f32], packed: &[f32]) {
        for (&reference, &packed) in reference.iter().zip(packed) {
            let (reference, packed) = (reference as f64, packed as f64);
            let diff = packed - reference;
            self.sum_sq_error += diff * diff;
            self.sum_sq_reference += reference * reference;
            self.max_abs_error = self.max_abs_error.max(diff.abs());
            self.changed += (diff != 0.0) as u64;
        }
        self.elements += reference.len().min(packed.len()) as u64;
    }

    /// Adds another accumulation.
    pub fn merge(&mut self, other: &ErrorStats) {
        self.elements += other.elements;
        self.sum_sq_error += other.sum_sq_error;
        self.sum_sq_reference += other.sum_sq_reference;
        self.max_abs_error = self.max_abs_error.max(other.max_abs_error);
        self.changed += other.changed;
    }

    /// Relative squared error: `sum (packed - reference)^2 / sum reference^2`. Zero if nothing
    /// changed, infinite if the reference is all zero but the packed values are not.
    pub fn relative_sq_error(&self) -> f64 {
        if self.sum_sq_error == 0.0 {
            0.0
        } else if self.sum_sq_reference == 0.0 {
            f64::INFINITY
        } else {
            self.sum_sq_error / self.sum_sq_reference
        }
    }

    /// Largest absolute difference relative to the RMS of the reference; 0 for an empty or
    /// all-zero reference.
    pub fn max_error_over_rms(&self) -> f64 {
        if self.elements == 0 || self.sum_sq_reference == 0.0 {
            return 0.0;
        }
        self.max_abs_error / (self.sum_sq_reference / self.elements as f64).sqrt()
    }

    /// Share of elements whose value changed, 0 to 1.
    pub fn changed_fraction(&self) -> f64 {
        if self.elements == 0 {
            0.0
        } else {
            self.changed as f64 / self.elements as f64
        }
    }
}

/// Result of packing one tensor.
#[derive(Clone, Debug, Serialize)]
pub struct TensorReport {
    /// Name of the weight tensor.
    pub name: String,
    /// Precision class.
    pub class: TensorClass,
    /// Accounting group of `moe-format`.
    pub group: Group,
    /// Packed format.
    pub format: PackFormat,
    /// Logical shape.
    pub shape: Vec<usize>,
    /// Number of weights.
    pub elements: u64,
    /// Bytes of the weight in the source checkpoint (without FP8 scale sidecars).
    pub source_bytes: u64,
    /// Bytes of the two planes in the cache, row padding included.
    pub packed_bytes: u64,
    /// Deviation from the values as stored in the checkpoint (BF16).
    pub vs_stored: ErrorStats,
    /// Deviation from the normative weights of the model specification: the FP8-rounded value
    /// for tensors with FP8 block scales, the stored value otherwise. This is the deviation
    /// from tier `exact`.
    pub vs_normative: ErrorStats,
}

/// Sums over the tensors of one class and format.
#[derive(Clone, Debug, Serialize)]
pub struct ClassReport {
    /// Precision class.
    pub class: TensorClass,
    /// Packed format.
    pub format: PackFormat,
    /// Number of tensors.
    pub tensors: u64,
    /// Number of weights.
    pub elements: u64,
    /// Source bytes.
    pub source_bytes: u64,
    /// Packed bytes.
    pub packed_bytes: u64,
    /// Deviation from the stored values, all tensors together.
    pub vs_stored: ErrorStats,
    /// Deviation from the normative weights, all tensors together.
    pub vs_normative: ErrorStats,
    /// Largest relative squared error against the normative weights of a single tensor.
    pub worst_tensor_relative_sq_error: f64,
}

/// Result of packing a checkpoint with a recipe.
#[derive(Clone, Debug, Serialize)]
pub struct RecipeReport {
    /// Name of the recipe.
    pub recipe: String,
    /// Hash of the recipe.
    pub recipe_hash: Digest,
    /// Identifier of the cache key.
    pub key_id: Digest,
    /// One entry per packed tensor, in cache order.
    pub tensors: Vec<TensorReport>,
    /// Whether the error measures were computed (`PackOptions::measure`).
    pub measured: bool,
    /// Sum of the source bytes of all packed tensors.
    pub source_bytes: u64,
    /// Sum of the packed bytes of all tensors.
    pub packed_bytes: u64,
    /// Size of all cache part files together.
    pub file_bytes: u64,
    /// Wall-clock seconds for reading, packing, measuring and writing.
    pub seconds: f64,
}

impl RecipeReport {
    /// Packing speed in GB (10^9 bytes) of source weights per second.
    pub fn source_gb_per_second(&self) -> f64 {
        if self.seconds > 0.0 {
            self.source_bytes as f64 / 1e9 / self.seconds
        } else {
            0.0
        }
    }

    /// Deviation of all packed tensors together: `(vs_stored, vs_normative)`.
    pub fn totals(&self) -> (ErrorStats, ErrorStats) {
        let mut totals = (ErrorStats::default(), ErrorStats::default());
        for tensor in &self.tensors {
            totals.0.merge(&tensor.vs_stored);
            totals.1.merge(&tensor.vs_normative);
        }
        totals
    }

    /// Sums per class and format, ordered by class.
    pub fn by_class(&self) -> Vec<ClassReport> {
        let mut classes: Vec<ClassReport> = Vec::new();
        for tensor in &self.tensors {
            let position = classes
                .iter()
                .position(|c| c.class == tensor.class && c.format == tensor.format);
            let index = position.unwrap_or_else(|| {
                classes.push(ClassReport {
                    class: tensor.class,
                    format: tensor.format,
                    tensors: 0,
                    elements: 0,
                    source_bytes: 0,
                    packed_bytes: 0,
                    vs_stored: ErrorStats::default(),
                    vs_normative: ErrorStats::default(),
                    worst_tensor_relative_sq_error: 0.0,
                });
                classes.len() - 1
            });
            let class = &mut classes[index];
            class.tensors += 1;
            class.elements += tensor.elements;
            class.source_bytes += tensor.source_bytes;
            class.packed_bytes += tensor.packed_bytes;
            class.vs_stored.merge(&tensor.vs_stored);
            class.vs_normative.merge(&tensor.vs_normative);
            class.worst_tensor_relative_sq_error = class
                .worst_tensor_relative_sq_error
                .max(tensor.vs_normative.relative_sq_error());
        }
        classes.sort_by_key(|c| (c.class, c.format));
        classes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_by_hand() {
        let mut stats = ErrorStats::default();
        stats.accumulate(&[1.0, -2.0, 0.0, 4.0], &[1.0, -1.5, 0.0, 5.0]);
        assert_eq!(stats.elements, 4);
        assert_eq!(stats.sum_sq_error, 1.25);
        assert_eq!(stats.sum_sq_reference, 21.0);
        assert_eq!(stats.max_abs_error, 1.0);
        assert_eq!(stats.changed, 2);
        assert_eq!(stats.relative_sq_error(), 1.25 / 21.0);
        assert_eq!(stats.changed_fraction(), 0.5);
        assert_eq!(stats.max_error_over_rms(), 1.0 / (21.0f64 / 4.0).sqrt());

        // Negative zero is not a change.
        let mut zero = ErrorStats::default();
        zero.accumulate(&[0.0, -0.0], &[-0.0, 0.0]);
        assert_eq!((zero.changed, zero.relative_sq_error()), (0, 0.0));

        let mut merged = stats;
        merged.merge(&zero);
        merged.merge(&stats);
        assert_eq!(merged.elements, 10);
        assert_eq!(merged.sum_sq_error, 2.5);
        assert_eq!(merged.changed, 4);

        let mut from_nothing = ErrorStats::default();
        from_nothing.accumulate(&[0.0], &[1.0]);
        assert_eq!(from_nothing.relative_sq_error(), f64::INFINITY);
        assert_eq!(ErrorStats::default().changed_fraction(), 0.0);
        assert_eq!(ErrorStats::default().max_error_over_rms(), 0.0);
    }
}
