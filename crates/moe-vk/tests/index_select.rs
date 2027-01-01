//! The selection in one kernel (`write.fast.index_select`): the positions, the addresses and every
//! bit of the output are those of the separate kernels, at every row stage, with ties at the
//! threshold, and for rows that select nothing. Nothing is written behind the last place of a row.

mod common;

use moe_vk::attn::{AttnOp, AttnShape, AttnSpec, AttnWeights};
use moe_vk::indexer::select_reference;
use moe_vk::kvstore::{KvStore, StoreExport, StorePrecision, StoreRow, StoreShape};
use moe_vk::synth::{random_matrix, random_vec};
use moe_vk::variant8::FastChoice;
use moe_vk::{Arena, ArenaPlan, CostModel, RowPlan, RunMode, UploadMode, WeightFormat};
use std::collections::BTreeMap;

fn fast(one: bool) -> FastChoice {
    let mut names = BTreeMap::from(
        [
            ("dattn_direct", "auto"),
            ("dattn_block", "block"),
            ("dattn_wide", "quad"),
            ("attn_chunk", "kloop"),
        ]
        .map(|(k, v)| (k.to_string(), v.to_string())),
    );
    if one {
        names.insert("index_select".into(), "one".into());
    }
    FastChoice::from_names(&names).unwrap()
}

/// Keys of the indexer with many equal scores: all zero, two of three the same, or all the same and
/// so large that their score is above or below that of the rows being written.
fn keys(n: usize, kind: u32) -> Vec<f32> {
    let mut k = random_vec(n * 128, 0.05, 3);
    let same: Vec<f32> = k[..128].to_vec();
    for (i, row) in k.chunks_mut(128).enumerate() {
        match kind {
            0 => row.fill(0.0),
            1 if i % 3 != 0 => row.copy_from_slice(&same),
            3 | 4 => {
                let by = if kind == 3 { 40.0 } else { -40.0 };
                row.iter_mut().zip(&same).for_each(|(k, s)| *k = by * s);
            }
            _ => {}
        }
    }
    k
}

#[test]
fn one_kernel_selects_as_four_do() {
    let Some((mut gpu, mut kernels)) = common::gpu("index_select") else {
        return;
    };
    let s = AttnShape::NANO;
    let mut norms = Vec::new();
    for n in [s.dim, s.idx_dim] {
        norms.extend(vec![1.; n as usize]);
        norms.extend(vec![0.; n as usize]);
    }
    let w = AttnWeights {
        qkv: random_matrix(WeightFormat::int_e4m4(6), 4608, 3072, 11),
        idx_kw: random_matrix(WeightFormat::BF16, 132, 3072, 12),
        idx_q: random_matrix(WeightFormat::int_e4m4(8), 512, 3072, 13),
        wo: random_matrix(WeightFormat::int_e4m4(6), 3072, 4096, 14),
        norms,
    };
    let mut plan = ArenaPlan::for_device(gpu.caps()).unwrap();
    let at = w.place(&mut plan, "a").unwrap();
    let mut arena = Arena::create(&mut gpu, plan).unwrap();
    w.upload(&mut gpu, &mut kernels, &mut arena, &at, UploadMode::Direct)
        .unwrap();
    let x = gpu.create_buffer(8 * 3072 * 4).unwrap();
    let y = gpu.create_buffer(8 * 3072 * 4).unwrap();
    let (mut compared, mut tied, mut full) = (0, 0, 0);
    // Rows that select nothing, a pass in which the second row is the first to select, and longer
    // ones up to a context whose end is no whole number of loads.
    for (n, stage, live, kind) in [
        (900usize, 2, 2, 2),
        (2047, 4, 4, 0),
        (2047, 2, 2, 2),
        (2600, 1, 1, 1),
        (2600, 4, 4, 3),
        (2600, 4, 4, 4),
        (4099, 3, 3, 1),
        (5003, 2, 2, 2),
        (6001, 8, 6, 1),
    ] {
        let data = StoreExport {
            len: n as u64,
            k: random_vec(n * 256, 0.02, 1),
            v: random_vec(n * 256, 0.03, 2),
            ki: keys(n, kind),
        };
        gpu.write_f32(x, 0, &random_vec(8 * 3072, 1., n as u64))
            .unwrap();
        let rows: Vec<_> = (0..live)
            .map(|j: u32| StoreRow {
                conversation: 1,
                parent: j.checked_sub(1),
            })
            .collect();
        let mut seen = Vec::new();
        for one in [false, true] {
            kernels.fast = fast(one);
            let shape = StoreShape {
                key_dim: s.head_dim,
                idx_dim: s.idx_dim,
                page_tokens: 256,
                pages_per_buffer: (n / 256 / 2 + 1) as u32,
                max_rows: 8,
                precision: StorePrecision::F32,
            };
            let mut store = KvStore::new(&mut gpu, shape).unwrap();
            store.open(1).unwrap();
            store.import(&mut gpu, 1, &data).unwrap();
            let spec = AttnSpec {
                shape: s,
                weights: at,
                norms: w.norms.clone(),
                stage,
                max_context: 20_480,
                plan: RowPlan::WIDE,
                strict: true,
                x,
                x_base: 0,
                y,
                y_base: 0,
            };
            let cost = CostModel::default();
            let mut op = AttnOp::new(&mut gpu, &mut kernels, &arena, &store, spec, &cost).unwrap();
            op.run(
                &mut gpu,
                &mut kernels,
                &arena,
                &mut store,
                &rows,
                RunMode::Measured,
            )
            .unwrap();
            let bits = |v: Vec<f32>| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
            let mut chosen = Vec::new();
            for r in 0..live {
                let context = n as u32 + r + 1;
                let got = op.read_selection(&gpu, r, context).unwrap();
                if context > s.topk {
                    let scores = op.read_scores(&gpu, r, context).unwrap();
                    assert_eq!(
                        got,
                        select_reference(&scores, s.topk as usize),
                        "{n} {r} {one}"
                    );
                    let least = got.iter().map(|p| scores[*p as usize]);
                    let least = least.fold(f32::INFINITY, f32::min);
                    let equal = scores.iter().filter(|x| **x == least).count();
                    tied += usize::from(equal > 1);
                    compared += 1;
                }
                chosen.push(got);
            }
            let out = bits(gpu.read_f32(y, 0, live as usize * 3072).unwrap());
            assert!(out.iter().any(|b| *b != 0));
            let starts = op.dispatches();
            seen.push((chosen, out, starts));
            // Once more without the last row: a position too many behind those of the row in front
            // would be in its place, where it stands until the next pass and nobody else writes.
            let rest = live - 1;
            let context = n as u32 + live;
            if rest > 0 && context > s.topk + 1 {
                let before = op.read_selection(&gpu, rest, context).unwrap();
                let store = &mut store;
                let mode = RunMode::Measured;
                op.run(
                    &mut gpu,
                    &mut kernels,
                    &arena,
                    store,
                    &rows[..rest as usize],
                    mode,
                )
                .unwrap();
                let after = op.read_selection(&gpu, rest, context).unwrap();
                assert_eq!(before, after, "{n} {one}: behind the last row");
                let scores = op.read_scores(&gpu, rest - 1, context - 1).unwrap();
                let got = op.read_selection(&gpu, rest - 1, context - 1).unwrap();
                let least = got.iter().map(|p| scores[*p as usize]);
                let least = least.fold(f32::INFINITY, f32::min);
                // The first equal one that had no place, and nothing higher behind it that would
                // be written over it.
                let out = (0..context - 1)
                    .find(|p| scores[*p as usize] == least && got.binary_search(p).is_err());
                let hides = |p: u32| scores[p as usize..].iter().any(|x| *x > least);
                full += usize::from(out.is_some_and(|p| !hides(p)));
            }
            op.free(&mut gpu);
            store.free(&mut gpu);
        }
        assert_eq!(seen[0].0, seen[1].0, "{n}");
        assert!(seen[0].1 == seen[1].1, "{n}: other bits");
        // That it is the other way at all.
        assert_eq!(seen[0].2 - seen[1].2, 4, "{n}: dispatches");
    }
    assert!(compared > 20 && tied > 10, "{compared} {tied}");
    // Either sign of the keys gives one kernel and the separate ones such a pass.
    assert!(
        full >= 2,
        "{full} passes whose last place goes to one of several equal scores"
    );
    println!(
        "index_select: {compared} selections, {tied} with ties at the threshold, {full} at the last place"
    );
}
