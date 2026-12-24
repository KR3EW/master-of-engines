//! Use the trunk's strict four-output tile for the two large input projections.
use crate::{
    kernelgen::{DenseKey, RowPlan, WeightFormat},
    trunkgen::{Epilogue, ProdKey},
    variant::dense::DenseVariant,
};

/// The tile uses the original row-major input and keeps the 64-lane tree.
/// `wave`: the wave tile of the same bits for two and more rows of the pass.
pub fn key(d: DenseKey, outputs: u32, wide: bool, wave: bool) -> Option<ProdKey> {
    if !d.strict
        || d.plan != RowPlan::WIDE
        || (d.rows > 4 && !wide)
        || d.cols != 3072
        // FP8 has the wave tile only, for two and more rows.
        || !((outputs == 4608
            && (d.format == WeightFormat::int_e4m4(6)
                || (d.format == WeightFormat::FP8 && wave && d.rows > 1)))
            || (outputs == 512 && d.format == WeightFormat::int_e4m4(8)))
    {
        return None;
    }
    let tile = DenseVariant::Tile {
        g: 4,
        shuffle: wave && d.rows > 1,
        rowvec: false,
        fma: false,
        word: false,
        bfe: true,
        w32: false,
    };
    Some(ProdKey {
        format: d.format,
        cols: d.cols,
        rows: d.rows,
        plan: d.plan,
        strict: true,
        epilogue: Epilogue::Store,
        variant: tile,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn the_wave_is_the_two_row_tile() {
        let d = |rows| DenseKey {
            format: WeightFormat::int_e4m4(6),
            cols: 3072,
            rows,
            plan: RowPlan::WIDE,
            strict: true,
        };
        let (_, wave2) = DenseVariant::waves()[0];
        for rows in [2, 3, 4, 8] {
            let k = |wave| key(d(rows), 4608, true, wave).map(|k| k.variant);
            assert_eq!(k(true), Some(wave2));
            assert_ne!(k(false), k(true));
        }
        assert_eq!(key(d(1), 4608, true, true), key(d(1), 4608, true, false));
    }
}
