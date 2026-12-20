//! Scalar reference implementations of the number formats found in checkpoints.
//!
//! Everything here is written for clarity and testability, one element at a time. Fast kernels
//! elsewhere are checked against these functions.
//!
//! | Module | Format | Bits | Used for |
//! |---|---|---|---|
//! | [`bf16`] | bfloat16 | 16 | dense weights |
//! | [`mod@f16`] | IEEE 754 binary16 | 16 | general purpose |
//! | [`f32le`] | IEEE 754 binary32 | 32 | router biases, block scales of the FP8 grid |
//! | [`e8m0`] | power-of-two scale | 8 | block scales |
//! | [`mxfp4`] | E2M1 elements with E8M0 block scales | 4 + 8/32 | routed experts |
//! | [`fp8`] | E4M3 elements with block scales | 8 + 8/32 | quantised dense weights |

pub mod bf16;
pub mod e8m0;
pub mod f16;
pub mod f32le;
pub mod fp8;
pub mod mxfp4;

use crate::error::FormatError;

/// Returns an error unless `actual == expected`.
pub(crate) fn check_len(
    what: &'static str,
    expected: usize,
    actual: usize,
) -> Result<(), FormatError> {
    if expected == actual {
        Ok(())
    } else {
        Err(FormatError::LengthMismatch {
            what,
            expected,
            actual,
        })
    }
}
