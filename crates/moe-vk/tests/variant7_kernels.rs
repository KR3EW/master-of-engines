//! Variants of the sixth search round on a real device: the router with a
//! parallel grouping writes the table of the standard router, word for
//! word, for 1 to 8 rows; the indexer's selection kernels with rows in the
//! grid give the attention output and selection of the standard program.
//! Skipped without a device.

mod common;

use moe_vk::kvstore::StorePrecision;
use moe_vk::variant::rig::{Ledger, Pipelines};
use moe_vk::variant4::small::{self as v4s, Small, SmallRig, SmallShape};
use moe_vk::variant7::attn::{AttnGrid, fast_attn, router_group};

#[test]
fn grouping_router_writes_the_table_of_the_standard() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant7 router") else {
        return;
    };
    let mut pipes = Pipelines::default();
    let mut ledger = Ledger::search();
    let small = SmallShape {
        d: 256,
        streams: 3,
        latent: 128,
        experts: 128,
        top_k: 6,
        eps: 1e-5,
    };
    for shape in [SmallShape::NANO, small] {
        let std_k = v4s::kernel(Small::Router, false, &shape).unwrap();
        let g = router_group(&shape).unwrap();
        let sp = pipes.get(&mut gpu, &mut kernels, &std_k).unwrap();
        let gp = pipes.get(&mut gpu, &mut kernels, &g).unwrap();
        for rows in 1..=8u32 {
            for seed in [41u64, 42, 43] {
                let rig = SmallRig::new(
                    &mut gpu,
                    &mut ledger,
                    Small::Router,
                    &shape,
                    rows,
                    seed * 100 + u64::from(rows),
                )
                .unwrap();
                let c = rig.check(&mut gpu, &[sp], &[gp]).unwrap();
                assert!(
                    c.ok,
                    "router e{} r{rows}: {} of {} words",
                    shape.experts, c.bit_equal, c.values
                );
                rig.free(&mut gpu, &mut ledger);
            }
        }
    }
}

#[test]
fn indexer_rows_in_the_grid_keep_output_and_selection() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant7 attention grid") else {
        return;
    };
    for precision in [StorePrecision::F32, StorePrecision::Fp8] {
        for context in [1500u32, 3000] {
            let mut g =
                AttnGrid::new(&mut gpu, &mut kernels, fast_attn(), precision, context).unwrap();
            for rows in 1..=4u32 {
                let a = g.run(&mut gpu, rows, false).unwrap();
                let b = g.run(&mut gpu, rows, true).unwrap();
                assert_eq!(a.selection, b.selection, "{precision:?} c{context} r{rows}");
                assert_eq!(a.y, b.y, "{precision:?} c{context} r{rows}");
                assert!(a.y.iter().all(|w| *w != 0x7FC0_0000));
            }
            g.free(&mut gpu);
        }
    }
}
