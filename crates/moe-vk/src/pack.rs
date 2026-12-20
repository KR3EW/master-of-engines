//! Packed matrices in the storage scheme of the kernels, and the scalar CPU
//! reference of the dense product (both live in [`moe_twin::format`]).
//!
//! Storage scheme (all formats): a matrix row is one record of 32-bit words:
//! for every block of 32 columns `bits` words holding the 32 element codes
//! LSB-first, followed by the block scales of that row.

pub use moe_twin::format::{
    Comparison, PackedMatrix, Reference, ScaleData, compare, dense_reference, tolerance,
};
