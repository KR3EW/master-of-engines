//! End-to-end software-only regression: both pools, pending records and ties.
mod common;
use moe_vk::attn::{AttnOp, AttnShape, AttnSpec, AttnWeights, reference};
use moe_vk::kvstore::{KvStore, StoreExport, StorePrecision, StoreRow, StoreShape};
use moe_vk::synth::{random_matrix, random_vec};
use moe_vk::{Arena, ArenaPlan, CostModel, RowPlan, RunMode, UploadMode, WeightFormat};
#[test]
#[ignore = "requires explicit software Vulkan device"]
fn full_width_with_pending() {
    let (mut gpu, mut kernels) = common::gpu("decode attention").expect("software driver");
    assert!(gpu.caps().device_type == "CPU" && gpu.caps().device_name.contains("llvmpipe"));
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
    w.check(&s).unwrap();
    let mut plan = ArenaPlan::for_device(gpu.caps()).unwrap();
    let at = w.place(&mut plan, "a").unwrap();
    let mut arena = Arena::create(&mut gpu, plan).unwrap();
    w.upload(&mut gpu, &mut kernels, &mut arena, &at, UploadMode::Direct)
        .unwrap();
    let x = gpu.create_buffer(4 * 3072 * 4).unwrap();
    let y = gpu.create_buffer(4 * 3072 * 4).unwrap();
    let xs = random_vec(3 * 3072, 1., 19);
    gpu.write_f32(x, 0, &xs).unwrap();
    for (n, stage, live, keys) in [
        (1024, 2, 2, 0),
        (2047, 4, 3, 2052),
        (18024, 2, 2, 18027),
        (18431, 3, 3, 18437),
    ] {
        let mut store = KvStore::new(
            &mut gpu,
            StoreShape {
                key_dim: s.head_dim,
                idx_dim: s.idx_dim,
                page_tokens: 256,
                pages_per_buffer: (n / 256 / 2 + 1) as u32,
                max_rows: 8,
                precision: StorePrecision::F32,
            },
        )
        .unwrap();
        let mut data = StoreExport {
            len: n as u64,
            k: random_vec(n * 256, 0.02, 1),
            v: random_vec(n * 256, 0.03, 2),
            ki: if n == 2047 {
                vec![0.; n * 128]
            } else {
                random_vec(n * 128, 0.05, 3)
            },
        };
        store.open(1).unwrap();
        store.import(&mut gpu, 1, &data).unwrap();
        assert_eq!(store.buffers(), 2);
        let mut op = AttnOp::new(
            &mut gpu,
            &mut kernels,
            &arena,
            &store,
            AttnSpec {
                shape: s,
                weights: at,
                norms: w.norms.clone(),
                stage,
                max_context: 18688,
                plan: RowPlan::WIDE,
                strict: true,
                x,
                x_base: 0,
                y,
                y_base: 0,
            },
            &CostModel::default(),
        )
        .unwrap();
        let rows: Vec<_> = (0u32..live as u32)
            .map(|j| StoreRow {
                conversation: 1,
                parent: j.checked_sub(1),
            })
            .collect();
        let pass = op
            .run(
                &mut gpu,
                &mut kernels,
                &arena,
                &mut store,
                &rows,
                RunMode::Measured,
            )
            .unwrap();
        assert_eq!(pass.indexer_bytes, pass.indexer_bytes_expected);
        assert_eq!(pass.keys_scored, keys);
        let ys = gpu.read_f32(y, 0, live * 3072).unwrap();
        for (j, row) in xs.as_chunks::<3072>().0.iter().take(live).enumerate() {
            let want = reference(&w, &s, RowPlan::WIDE, row, &data.k, &data.v, &data.ki);
            assert_eq!(
                op.read_selection(&gpu, j as u32, (n + j + 1) as u32)
                    .unwrap(),
                want.selection
            );
            for (i, (a, b)) in ys[j * 3072..][..3072].iter().zip(&want.m).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{n} row {j} col {i}: {a} != {b}");
            }
            data.k.extend(want.k);
            data.v.extend(want.v);
            data.ki.extend(want.ki);
        }
    }
}
