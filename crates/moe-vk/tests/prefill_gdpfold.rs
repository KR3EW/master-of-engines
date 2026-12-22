//! The folded preparation of the GDP projections (convolution and preparation in one
//! pass) against the two kernels it replaces: the same words in the projections, in the
//! window after the chunk and in the snapshots.

mod common;

use common::random_vec;
use moe_vk::device::{Cmd, GridSrc};
use moe_vk::prefill::gdpconv::ConvStages;
use moe_vk::prefill::gdpseq::{GdpPackKey, LayerCase, fold};
use moe_vk::prefill::kern::PfKey;
use moe_vk::prefill::ops::pipeline;
use moe_vk::trunk_ref::GdpShape;

/// Most rows of a case: two blocks and a part of a third.
const ROWS: u32 = 130;

#[test]
fn folded_preparation_writes_the_words_of_the_two_kernels() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("folded_preparation_writes_the_words_of_the_two_kernels")
    else {
        return;
    };
    let s = GdpShape::NANO;
    let plan = fold::FoldPlan::DEFAULT;
    let stride = LayerCase::proj_stride(&s);
    let ch = s.channels();
    let slot = s.layer_words().next_multiple_of(4);
    let edge_key = plan.edge(&s);
    let edge_words = edge_key.plan.edge_words(&s, ROWS);
    // Parameters: snapshot table, gate parameters of the layer, taps.
    let (layer, taps) = (64, 64 + 2 * s.heads);

    let raw = random_vec((ROWS * stride) as usize, 2.0, 51);
    let state = random_vec((4 * slot) as usize, 1.0, 52);
    let work = gpu
        .create_buffer((u64::from(ROWS * stride) + edge_words) * 4)
        .unwrap();
    let pool = gpu.create_buffer(u64::from(4 * slot) * 4).unwrap();
    let params = gpu.create_buffer(u64::from(taps + 4 * ch) * 4).unwrap();
    let ctl = gpu.create_buffer(64).unwrap();
    let mut gates: Vec<f32> = (0..s.heads).map(|h| -0.01 - 0.05 * h as f32).collect();
    gates.extend(random_vec(s.heads as usize, 1.0, 53));
    gpu.write_f32(params, u64::from(layer), &gates).unwrap();
    gpu.write_f32(
        params,
        u64::from(taps),
        &random_vec((4 * ch) as usize, 0.6, 54),
    )
    .unwrap();

    let conv = PfKey::Conv {
        channels: ch,
        taps: s.taps,
    };
    let conv = pipeline(&mut gpu, &mut kernels, &conv).unwrap();
    let pack = PfKey::GdpPack(GdpPackKey { shape: s, lanes: 4 });
    let pack = pipeline(&mut gpu, &mut kernels, &pack).unwrap();
    let edge = pipeline(&mut gpu, &mut kernels, &PfKey::ConvPar(edge_key)).unwrap();
    let (id, glsl) = fold::source(&s, plan).unwrap();
    let words = kernels.compiler.spirv(&glsl).unwrap();
    let folded = gpu.pipeline(&id, &words).unwrap();

    for (rows, snaps) in [
        (1, vec![0]),
        (2, vec![0, 1]),
        (3, vec![1]),
        (5, vec![3]),
        (64, vec![62, 63]),
        (65, vec![63, 64]),
        (ROWS, vec![0, 127]),
    ] {
        let mut table = vec![snaps.len() as u32];
        for (i, row) in snaps.iter().enumerate() {
            table.extend([*row, slot * (2 + i as u32)]);
        }
        gpu.write_u32(params, 0, &table).unwrap();
        gpu.write_u32(ctl, 0, &[1, 1, 1, 0, 1, rows, 0, 0]).unwrap();
        let at = ConvStages {
            pool,
            work,
            params,
            proj: (0, stride),
            taps,
            src_slot: 0,
            dst_slot: slot,
            snap_base: 0,
            window: 0,
            edge: (ROWS * stride, edge_words),
            rows,
        };
        let pc = fold::constants(&at, layer);
        let mut pack_pc = pc;
        pack_pc[3] = layer;
        let go = |pipeline, pc, grid| {
            vec![Cmd::Dispatch {
                pipeline,
                buffers: [ctl, pool, work, work, params, params],
                pc,
                grid: GridSrc::Fixed(grid),
            }]
        };
        let blocks = rows.div_ceil(plan.block);
        let two = [
            go(conv, pc, [1, ch.div_ceil(64), 1]),
            go(pack, pack_pc, [s.heads, rows, 1]),
        ];
        let one = [
            go(edge, pc, [ch.div_ceil(64), blocks, 1]),
            go(folded, pc, [s.heads, blocks, 1]),
        ];
        let mut run = |passes: &[Vec<Cmd>]| {
            gpu.write_f32(work, 0, &raw).unwrap();
            gpu.write_f32(pool, 0, &state).unwrap();
            for pass in passes {
                gpu.run_once(std::slice::from_ref(pass)).unwrap();
            }
            (
                gpu.read_u32(work, 0, (rows * stride) as usize).unwrap(),
                gpu.read_u32(pool, 0, (4 * slot) as usize).unwrap(),
            )
        };
        let (want, got) = (run(&two), run(&one));
        let before: Vec<u32> = raw[..(rows * stride) as usize]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        assert_ne!(want.0, before, "{rows} rows: nothing was prepared");
        let differ = |a: &[u32], b: &[u32]| a.iter().zip(b).filter(|(a, b)| a != b).count();
        assert_eq!(
            (differ(&got.0, &want.0), differ(&got.1, &want.1)),
            (0, 0),
            "{rows} rows: projections, states"
        );
    }
}
