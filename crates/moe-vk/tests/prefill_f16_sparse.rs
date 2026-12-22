//! The kernel of the active expert columns of the rounding class
//! `device-f16` on a real device against its twin: per route tile the
//! ascending list of the hidden columns that are non-zero in any row.

mod common;

use moe_twin::expert::ExpertShape;
use moe_vk::prefill::f16::sparse::{active_columns, active_on_device, list_words};

#[test]
fn active_columns_match_the_twin() {
    let test = "active_columns_match_the_twin";
    let Some((mut gpu, mut kernels)) = common::gpu(test) else {
        return;
    };
    let shape = ExpertShape {
        latent: 64,
        hidden: 4096,
        top_k: 10,
    };
    let hidden = shape.hidden as usize;
    // Tiles of 1, 32, 7 and 64 rows, an all-zero tile among them.
    let sizes = [1u32, 32, 7, 64, 3];
    let mut tiles = Vec::new();
    let mut p0 = 0u32;
    for (e, n) in sizes.iter().enumerate() {
        tiles.extend_from_slice(&[e as u32, p0, *n, 0]);
        p0 += n;
    }
    let mut h = vec![0f32; p0 as usize * hidden];
    let mut s = 0x2545_F491_4F6C_DD1Du64;
    for (t, tile) in tiles.chunks(4).enumerate() {
        if t == 4 {
            continue;
        }
        for p in tile[1]..tile[1] + tile[2] {
            for c in 0..hidden {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                // Columns 0, 31, 32 and the last one in some rows; one in
                // ten of a third of the others.
                let edge = matches!(c, 0 | 31 | 32) || c + 1 == hidden;
                if (edge && s.is_multiple_of(3)) || (c % 3 == t % 3 && s.is_multiple_of(10)) {
                    h[p as usize * hidden + c] = if s.is_multiple_of(7) { -1.5 } else { 0.25 };
                }
            }
        }
    }
    // A negative zero is a zero.
    h[5] = -0.0;
    let lists = active_on_device(&mut gpu, &mut kernels, &shape, &tiles, &h).unwrap();
    let lw = list_words(&shape) as usize;
    for (t, tile) in tiles.chunks(4).enumerate() {
        let rows = &h[tile[1] as usize * hidden..][..tile[2] as usize * hidden];
        let want = active_columns(rows, hidden);
        let l = &lists[t * lw..][..lw];
        assert_eq!(l[0] as usize, want.len(), "tile {t}: count");
        assert_eq!(&l[1..1 + want.len()], &want[..], "tile {t}: columns");
    }
    assert_eq!(lists[4 * lw], 0, "the all-zero tile has an empty list");
}
