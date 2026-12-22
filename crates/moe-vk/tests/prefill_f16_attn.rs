//! The union attention of the rounding class `device-f16` on a real device,
//! with its two products replaced by the plain `f32` kernel that adds in
//! the twin's order: every exact stage and the mixed output must give the
//! twin's bits, and the result must stay close to the row-by-row kernels of
//! the path. (The matrix instructions themselves do not run on every
//! device; the class checks them against its bound on the target device.)

mod common;

use moe_twin::attn::AttnShape;
use moe_vk::prefill::f16::attn::{Products, RigConfig, rig};

fn run(test: &str, context: u32, rows: u32, tile: u32, churn: f64) {
    run_with(
        test,
        context,
        rows,
        tile,
        churn,
        Products::Twin { tm: 64, tn: 64 },
    );
}

fn run_with(test: &str, context: u32, rows: u32, tile: u32, churn: f64, products: Products) {
    let Some((mut gpu, mut kernels)) = common::gpu(test) else {
        return;
    };
    let cfg = RigConfig {
        shape: AttnShape::NANO,
        context,
        rows,
        tile,
        products,
        churn,
        rounds: 1,
        budget_s: 0.1,
        baseline: true,
        full_twin: true,
    };
    let r = rig(&mut gpu, &mut kernels, &cfg).unwrap();
    eprintln!("{test}: {}", serde_json::to_string(&r).unwrap());
    assert_eq!(r["exact_stages_ok"], true, "{r}");
    assert_eq!(
        r["exact_stages"]["mixed_values_differing_from_twin"], 0,
        "{r}"
    );
    // FP16 queries, keys, weights and values against the `f32` kernels.
    let d = r["max_difference_to_row_by_row_per_rms"].as_f64().unwrap();
    assert!(d < 2e-2, "difference to the row-by-row kernels: {d}");
}

#[test]
fn union_attention_matches_its_twin_with_a_selection() {
    run(
        "union_attention_matches_its_twin_with_a_selection",
        2304,
        16,
        8,
        0.1,
    );
}

#[test]
fn union_attention_matches_its_twin_without_a_selection() {
    // Twelve rows in tiles of eight: the last tile is partial.
    run(
        "union_attention_matches_its_twin_without_a_selection",
        1024,
        12,
        8,
        0.0,
    );
}

#[test]
fn union_attention_matches_its_twin_across_the_selection_size() {
    // Rows with 2,045 to 2,052 earlier positions: the selection starts in
    // the tile.
    run(
        "union_attention_matches_its_twin_across_the_selection_size",
        2052,
        8,
        4,
        0.3,
    );
}

#[test]
fn union_attention_matches_its_twin_with_larger_tiles() {
    // Forty rows in tiles of sixteen: three tiles, the last partial; four
    // query row tiles per tile.
    run(
        "union_attention_matches_its_twin_with_larger_tiles",
        2304,
        40,
        16,
        0.05,
    );
}

#[test]
fn gathering_products_match_the_twin() {
    // The products read keys, values and queries themselves: four rows
    // fill a tile; with and without a selection, a partial last tile.
    let g = Products::TwinGather { tm: 64, tn: 64 };
    run_with("gathering_products_with_a_selection", 2304, 14, 4, 0.1, g);
    run_with("gathering_products_without_a_selection", 900, 10, 4, 0.0, g);
    run_with(
        "gathering_products_across_the_selection_size",
        2052,
        8,
        8,
        0.3,
        g,
    );
}
