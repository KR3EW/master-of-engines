//! Use the trunk's strict four-output tile for the two large input projections.
use crate::{
    kernelgen::{DenseKey, RowPlan, WeightFormat},
    trunkgen::{Epilogue, ProdKey},
    variant::dense::DenseVariant,
};

/// The tile uses the original row-major input and keeps the 64-lane tree.
pub fn key(d: DenseKey, outputs: u32, wide: bool) -> Option<ProdKey> {
    if !d.strict
        || d.plan != RowPlan::WIDE
        || (d.rows > 4 && !wide)
        || d.cols != 3072
        || !((outputs == 4608 && d.format == WeightFormat::int_e4m4(6))
            || (outputs == 512 && d.format == WeightFormat::int_e4m4(8)))
    {
        return None;
    }
    Some(ProdKey {
        format: d.format,
        cols: d.cols,
        rows: d.rows,
        plan: d.plan,
        strict: true,
        epilogue: Epilogue::Store,
        variant: DenseVariant::Tile {
            g: 4,
            shuffle: false,
            rowvec: false,
            fma: false,
            word: false,
            bfe: true,
            w32: false,
        },
    })
}
