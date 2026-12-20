//! The kernels of the dense trunk on a real device: every kernel against
//! the scalar twin, bundles against single rows, chains and trees against
//! step-by-step passes, discard, state export and import, the byte and
//! dispatch counters, and the parameters that must not change a bit.

mod common;

use moe_vk::gdp::{GdpLayerData, GdpShape, PassRow};
use moe_vk::kernelgen::{Scale, WeightFormat};
use moe_vk::trunk_ref::{SublayerTrace, forward_ref};
use moe_vk::trunk_run::{HostSublayer, Trunk, TrunkModel, TrunkOptions};
use moe_vk::trunk_selftest::{SynthTrunk, bits_equal, synthetic_model, synthetic_streams};
use moe_vk::{CostModel, Gpu, Kernels, RunMode};

fn build(gpu: &mut Gpu, kernels: &mut Kernels, model: &TrunkModel, stage: u32) -> Trunk {
    let mut opts = TrunkOptions::new(stage);
    opts.slots = 12;
    Trunk::build(gpu, kernels, model, &opts, &CostModel::default()).unwrap()
}

fn root(conversation: u64) -> PassRow {
    PassRow {
        conversation,
        parent: None,
    }
}

fn chain(conversation: u64, n: u32) -> Vec<PassRow> {
    (0..n)
        .map(|i| PassRow {
            conversation,
            parent: i.checked_sub(1),
        })
        .collect()
}

/// One token through the CPU twin: new streams and the traces.
fn twin(
    model: &TrunkModel,
    x: &[f32],
    state: &mut [GdpLayerData],
) -> (Vec<f32>, Vec<SublayerTrace>) {
    let mut streams = x.to_vec();
    let traces = forward_ref(model, &mut streams, state);
    (streams, traces)
}

fn assert_bits(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let differing = got
        .iter()
        .zip(want)
        .filter(|(a, b)| !moe_vk::mathfn::same_bits(**a, **b))
        .count();
    if differing > 0 {
        let (i, (a, b)) = got
            .iter()
            .zip(want)
            .enumerate()
            .find(|(_, (a, b))| !moe_vk::mathfn::same_bits(**a, **b))
            .unwrap();
        panic!(
            "{what}: {differing} of {} values differ, first at {i}: {a:e} against {b:e}",
            got.len()
        );
    }
}

fn assert_state(what: &str, got: &[GdpLayerData], want: &[GdpLayerData]) {
    assert_eq!(got.len(), want.len(), "{what}: layers");
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert_bits(&format!("{what}: state matrix of layer {i}"), &a.z, &b.z);
        assert_bits(
            &format!("{what}: window of layer {i}"),
            &a.window,
            &b.window,
        );
    }
}

/// A second shape that exercises the general paths: value width below the
/// lane count, two Householder steps, three taps, two streams.
fn odd_shape() -> SynthTrunk {
    SynthTrunk {
        d: 96,
        streams: 2,
        gdp: GdpShape {
            heads: 4,
            key_dim: 20,
            value_dim: 24,
            steps: 2,
            taps: 3,
        },
        hidden: 96,
        pattern: "M".into(),
        gdp_format: WeightFormat::BF16,
        ffn_format: WeightFormat::FP8,
        seed: 0x0DD,
    }
}

#[test]
fn every_kernel_matches_the_scalar_twin() {
    let Some((mut gpu, mut kernels)) = common::gpu("every_kernel_matches_the_scalar_twin") else {
        return;
    };
    let mut cases: Vec<(String, SynthTrunk, Vec<u32>)> = Vec::new();
    for (name, format) in [
        ("bf16", WeightFormat::BF16),
        ("fp8", WeightFormat::FP8),
        ("i8", WeightFormat::int(8)),
        ("i4", WeightFormat::int(4)),
        ("mxfp4", WeightFormat::MXFP4),
    ] {
        let stages = if name == "bf16" {
            vec![1, 2, 4, 8]
        } else {
            vec![4]
        };
        for pattern in ["M", "-"] {
            cases.push((
                format!("{pattern} {name}"),
                SynthTrunk {
                    pattern: pattern.into(),
                    gdp_format: format,
                    ffn_format: format,
                    ..SynthTrunk::small()
                },
                stages.clone(),
            ));
        }
    }
    cases.push(("M odd shape".into(), odd_shape(), vec![1, 8]));
    let mut compared = 0usize;
    for (name, cfg, stages) in cases {
        let model = synthetic_model(&cfg).unwrap();
        let g = cfg.gdp;
        for stage in stages {
            let what = format!("{name} R={stage}");
            let mut trunk = build(&mut gpu, &mut kernels, &model, stage);
            trunk.open(&mut gpu, 7).unwrap();
            let mut state = model.zero_state();
            // Two committed tokens first, so that the state is not zero.
            for t in 0..2 {
                let x = synthetic_streams(&model, 100 + t);
                trunk.write_streams(&mut gpu, 0, &x).unwrap();
                trunk
                    .forward(&mut gpu, &[root(7)], RunMode::Measured)
                    .unwrap();
                trunk.commit(&[0]).unwrap();
                twin(&model, &x, &mut state);
            }
            // Then a chain of `stage` rows in one pass.
            let xs: Vec<Vec<f32>> = (0..stage)
                .map(|n| synthetic_streams(&model, 200 + u64::from(n)))
                .collect();
            for (n, x) in xs.iter().enumerate() {
                trunk.write_streams(&mut gpu, n as u32, x).unwrap();
            }
            trunk
                .forward(&mut gpu, &chain(7, stage), RunMode::Measured)
                .unwrap();
            for (n, x) in xs.iter().enumerate() {
                let n32 = n as u32;
                let (streams, traces) = twin(&model, x, &mut state);
                let t = &traces[0];
                assert_bits(
                    &format!("{what} row {n}: read"),
                    &trunk.read_normed(&gpu, n32).unwrap(),
                    &t.read,
                );
                if cfg.pattern == "M" {
                    assert_bits(
                        &format!("{what} row {n}: projections"),
                        &trunk.read_proj(&gpu, n32, g.proj_rows() as usize).unwrap(),
                        &t.proj,
                    );
                    assert_bits(
                        &format!("{what} row {n}: gated read-out"),
                        &trunk.read_gated(&gpu, n32, g.gate_len() as usize).unwrap(),
                        &t.gated,
                    );
                    let rows = trunk.rows.as_ref().unwrap();
                    assert_state(
                        &format!("{what} row {n}"),
                        &rows.export_row(&gpu, n32).unwrap(),
                        &state,
                    );
                } else {
                    assert_bits(
                        &format!("{what} row {n}: inner values"),
                        &trunk.read_hidden(&gpu, n32, cfg.hidden as usize).unwrap(),
                        &t.hidden,
                    );
                }
                assert_bits(
                    &format!("{what} row {n}: update"),
                    &trunk.read_update(&gpu, n32).unwrap(),
                    &t.update,
                );
                assert_bits(
                    &format!("{what} row {n}: streams"),
                    &trunk.read_streams(&gpu, n32).unwrap(),
                    &streams,
                );
                compared += t.read.len() + t.update.len() + streams.len();
            }
            trunk.free(&mut gpu);
        }
    }
    println!("{compared} values bit-equal to the scalar twin");
}

/// Conversations with different histories, built token by token.
fn warm_up(
    gpu: &mut Gpu,
    trunk: &mut Trunk,
    model: &TrunkModel,
    conversations: u32,
) -> Vec<Vec<GdpLayerData>> {
    let mut states = Vec::new();
    for c in 0..conversations {
        trunk.open(gpu, u64::from(c)).unwrap();
        let mut state = model.zero_state();
        for t in 0..=c % 3 {
            let x = synthetic_streams(model, 1000 + u64::from(c) * 10 + u64::from(t));
            trunk.write_streams(gpu, 0, &x).unwrap();
            trunk
                .forward(gpu, &[root(u64::from(c))], RunMode::Batched)
                .unwrap();
            trunk.commit(&[0]).unwrap();
            twin(model, &x, &mut state);
        }
        states.push(state);
    }
    states
}

#[test]
fn bundle_rows_equal_single_rows_at_every_stage() {
    let Some((mut gpu, mut kernels)) = common::gpu("bundle_rows_equal_single_rows_at_every_stage")
    else {
        return;
    };
    let model = synthetic_model(&SynthTrunk::small()).unwrap();
    let mut big = build(&mut gpu, &mut kernels, &model, 8);
    let states = warm_up(&mut gpu, &mut big, &model, 8);
    let xs: Vec<Vec<f32>> = (0..8)
        .map(|c| synthetic_streams(&model, 3000 + c))
        .collect();
    // Eight rows of eight conversations in one pass.
    for (c, x) in xs.iter().enumerate() {
        big.write_streams(&mut gpu, c as u32, x).unwrap();
    }
    let rows: Vec<PassRow> = (0..8).map(root).collect();
    big.forward(&mut gpu, &rows, RunMode::Batched).unwrap();
    let bundle: Vec<Vec<f32>> = (0..8).map(|c| big.read_streams(&gpu, c).unwrap()).collect();
    let bundle_state: Vec<Vec<GdpLayerData>> = (0..8)
        .map(|c| big.rows.as_ref().unwrap().export_row(&gpu, c).unwrap())
        .collect();
    // The twin agrees.
    for c in 0..8 {
        let mut state = states[c].clone();
        let (want, _) = twin(&model, &xs[c], &mut state);
        assert_bits(
            &format!("bundle row {c} against the twin"),
            &bundle[c],
            &want,
        );
        assert_state(&format!("bundle row {c}"), &bundle_state[c], &state);
    }
    big.discard();
    // Every row alone: in the stage-8 recording, and in recordings of the
    // other stages after moving the state over by export and import.
    for c in 0..8u32 {
        big.write_streams(&mut gpu, 0, &xs[c as usize]).unwrap();
        big.forward(&mut gpu, &[root(u64::from(c))], RunMode::Batched)
            .unwrap();
        assert_bits(
            &format!("row {c} alone at stage 8"),
            &big.read_streams(&gpu, 0).unwrap(),
            &bundle[c as usize],
        );
        big.discard();
    }
    for stage in [1u32, 2, 4] {
        let mut small = build(&mut gpu, &mut kernels, &model, stage);
        for c in 0..8u32 {
            let exported = big
                .rows
                .as_ref()
                .unwrap()
                .export(&gpu, u64::from(c))
                .unwrap();
            small
                .rows
                .as_mut()
                .unwrap()
                .import(&mut gpu, u64::from(c), &exported)
                .unwrap();
        }
        for first in (0..8u32).step_by(stage as usize) {
            let part: Vec<PassRow> = (first..first + stage).map(|c| root(u64::from(c))).collect();
            for i in 0..stage {
                small
                    .write_streams(&mut gpu, i, &xs[(first + i) as usize])
                    .unwrap();
            }
            small.forward(&mut gpu, &part, RunMode::Batched).unwrap();
            for i in 0..stage {
                let c = (first + i) as usize;
                assert_bits(
                    &format!("row {c} in a bundle of {stage}"),
                    &small.read_streams(&gpu, i).unwrap(),
                    &bundle[c],
                );
                assert_state(
                    &format!("row {c} in a bundle of {stage}"),
                    &small.rows.as_ref().unwrap().export_row(&gpu, i).unwrap(),
                    &bundle_state[c],
                );
            }
        }
        small.free(&mut gpu);
    }
    big.free(&mut gpu);
}

#[test]
fn live_rows_below_the_stage() {
    let Some((mut gpu, mut kernels)) = common::gpu("live_rows_below_the_stage") else {
        return;
    };
    let model = synthetic_model(&SynthTrunk::small()).unwrap();
    let xs: Vec<Vec<f32>> = (0..3)
        .map(|c| synthetic_streams(&model, 4000 + c))
        .collect();
    let mut results = Vec::new();
    for stage in [4u32, 8] {
        let mut trunk = build(&mut gpu, &mut kernels, &model, stage);
        trunk.open(&mut gpu, 0).unwrap();
        for (i, x) in xs.iter().enumerate() {
            trunk.write_streams(&mut gpu, i as u32, x).unwrap();
        }
        trunk
            .forward(&mut gpu, &chain(0, 3), RunMode::Batched)
            .unwrap();
        results.push(
            (0..3)
                .map(|i| trunk.read_streams(&gpu, i).unwrap())
                .collect::<Vec<_>>(),
        );
        assert!(
            trunk
                .forward(&mut gpu, &chain(0, stage + 1), RunMode::Batched)
                .is_err()
        );
        assert!(trunk.forward(&mut gpu, &[], RunMode::Batched).is_err());
        trunk.free(&mut gpu);
    }
    for i in 0..3 {
        assert_bits(
            &format!("row {i}: stage 4 against 8"),
            &results[0][i],
            &results[1][i],
        );
    }
}

#[test]
fn chain_in_one_pass_equals_steps_with_commits() {
    let Some((mut gpu, mut kernels)) = common::gpu("chain_in_one_pass_equals_steps_with_commits")
    else {
        return;
    };
    let model = synthetic_model(&SynthTrunk::small()).unwrap();
    let mut trunk = build(&mut gpu, &mut kernels, &model, 8);
    let states = warm_up(&mut gpu, &mut trunk, &model, 2);
    let xs: Vec<Vec<f32>> = (0..8)
        .map(|c| synthetic_streams(&model, 5000 + c))
        .collect();
    let snapshot = trunk.rows.as_mut().unwrap().snapshot(&mut gpu, 1).unwrap();

    // Eight tokens of conversation 1 as a chain in one pass.
    for (i, x) in xs.iter().enumerate() {
        trunk.write_streams(&mut gpu, i as u32, x).unwrap();
    }
    let before = gpu.counters.clone();
    trunk
        .forward(&mut gpu, &chain(1, 8), RunMode::Batched)
        .unwrap();
    assert_eq!(gpu.counters.submissions - before.submissions, 1);
    assert_eq!(gpu.counters.dispatches - before.dispatches, 11);
    let in_one: Vec<Vec<f32>> = (0..8)
        .map(|i| trunk.read_streams(&gpu, i).unwrap())
        .collect();
    // The twin, token by token.
    let mut state = states[1].clone();
    for (i, x) in xs.iter().enumerate() {
        let (want, _) = twin(&model, x, &mut state);
        assert_bits(
            &format!("chain row {i} against the twin"),
            &in_one[i],
            &want,
        );
    }
    trunk.commit(&(0..8).collect::<Vec<_>>()).unwrap();
    let rows = trunk.rows.as_mut().unwrap();
    let after_chain = rows.export(&gpu, 1).unwrap();
    assert_state("chain, committed", &after_chain, &state);

    // Back to the snapshot, then the same tokens one pass each with a commit.
    rows.rollback(&mut gpu, 1, snapshot).unwrap();
    assert_state("rollback", &rows.export(&gpu, 1).unwrap(), &states[1]);
    for (i, x) in xs.iter().enumerate() {
        trunk.write_streams(&mut gpu, 0, x).unwrap();
        trunk
            .forward(&mut gpu, &[root(1)], RunMode::Batched)
            .unwrap();
        assert_bits(
            &format!("step {i} against the chain"),
            &trunk.read_streams(&gpu, 0).unwrap(),
            &in_one[i],
        );
        trunk.commit(&[0]).unwrap();
    }
    let rows = trunk.rows.as_mut().unwrap();
    assert_state(
        "steps, committed",
        &rows.export(&gpu, 1).unwrap(),
        &after_chain,
    );

    // Back again, then in chains of 3 + 5 with a commit in between.
    rows.rollback(&mut gpu, 1, snapshot).unwrap();
    rows.release_snapshot(snapshot);
    for (first, n) in [(0usize, 3u32), (3, 5)] {
        for i in 0..n {
            trunk
                .write_streams(&mut gpu, i, &xs[first + i as usize])
                .unwrap();
        }
        trunk
            .forward(&mut gpu, &chain(1, n), RunMode::Batched)
            .unwrap();
        for i in 0..n {
            assert_bits(
                &format!("part {first}+{i} against the chain"),
                &trunk.read_streams(&gpu, i).unwrap(),
                &in_one[first + i as usize],
            );
        }
        trunk.commit(&(0..n).collect::<Vec<_>>()).unwrap();
    }
    let rows = trunk.rows.as_ref().unwrap();
    assert_state(
        "parts, committed",
        &rows.export(&gpu, 1).unwrap(),
        &after_chain,
    );
    // Conversation 0 was never touched by any of this.
    assert_state("bystander", &rows.export(&gpu, 0).unwrap(), &states[0]);
    trunk.free(&mut gpu);
}

#[test]
fn tree_of_rows_over_two_conversations() {
    let Some((mut gpu, mut kernels)) = common::gpu("tree_of_rows_over_two_conversations") else {
        return;
    };
    let model = synthetic_model(&SynthTrunk::small()).unwrap();
    let mut trunk = build(&mut gpu, &mut kernels, &model, 8);
    let states = warm_up(&mut gpu, &mut trunk, &model, 2);
    // Row: (conversation, parent). Two branches of conversation 0 that share
    // row 0, and a chain of conversation 1 in between.
    let shape: [(u64, Option<u32>); 7] = [
        (0, None),
        (0, Some(0)),
        (1, None),
        (0, Some(0)),
        (1, Some(2)),
        (0, Some(3)),
        (0, Some(1)),
    ];
    let rows: Vec<PassRow> = shape
        .iter()
        .map(|(conversation, parent)| PassRow {
            conversation: *conversation,
            parent: *parent,
        })
        .collect();
    let xs: Vec<Vec<f32>> = (0..7)
        .map(|c| synthetic_streams(&model, 6000 + c))
        .collect();
    for (i, x) in xs.iter().enumerate() {
        trunk.write_streams(&mut gpu, i as u32, x).unwrap();
    }
    trunk.forward(&mut gpu, &rows, RunMode::Batched).unwrap();
    // The twin follows every row's path.
    let mut after: Vec<Vec<GdpLayerData>> = Vec::new();
    for (i, (conversation, parent)) in shape.iter().enumerate() {
        let mut state = match parent {
            Some(p) => after[*p as usize].clone(),
            None => states[*conversation as usize].clone(),
        };
        let (want, _) = twin(&model, &xs[i], &mut state);
        assert_bits(
            &format!("tree row {i}"),
            &trunk.read_streams(&gpu, i as u32).unwrap(),
            &want,
        );
        assert_state(
            &format!("tree row {i}"),
            &trunk
                .rows
                .as_ref()
                .unwrap()
                .export_row(&gpu, i as u32)
                .unwrap(),
            &state,
        );
        after.push(state);
    }
    // Broken commits are refused and change nothing.
    assert!(trunk.commit(&[1]).is_err());
    assert!(trunk.commit(&[0, 1, 3]).is_err());
    assert!(trunk.commit(&[0, 9]).is_err());
    // Branch 0 -> 3 -> 5 of conversation 0 and row 2 of conversation 1.
    trunk.commit(&[0, 2, 3, 5]).unwrap();
    let r = trunk.rows.as_ref().unwrap();
    assert_state("conversation 0", &r.export(&gpu, 0).unwrap(), &after[5]);
    assert_state("conversation 1", &r.export(&gpu, 1).unwrap(), &after[2]);
    assert_eq!(r.pending_rows(), 0);
    // Rows of unknown conversations and forward references are refused.
    assert!(
        trunk
            .forward(&mut gpu, &[root(9)], RunMode::Batched)
            .is_err()
    );
    let bad = [
        PassRow {
            conversation: 0,
            parent: Some(1),
        },
        root(0),
    ];
    assert!(trunk.forward(&mut gpu, &bad, RunMode::Batched).is_err());
    let foreign = [
        root(0),
        PassRow {
            conversation: 1,
            parent: Some(0),
        },
    ];
    assert!(trunk.forward(&mut gpu, &foreign, RunMode::Batched).is_err());
    trunk.free(&mut gpu);
}

#[test]
fn discard_is_free_and_recomputing_gives_the_same_bits() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("discard_is_free_and_recomputing_gives_the_same_bits")
    else {
        return;
    };
    let model = synthetic_model(&SynthTrunk::small()).unwrap();
    let mut trunk = build(&mut gpu, &mut kernels, &model, 4);
    let states = warm_up(&mut gpu, &mut trunk, &model, 2);
    let xs: Vec<Vec<f32>> = (0..4)
        .map(|c| synthetic_streams(&model, 7000 + c))
        .collect();
    let free_before = trunk.rows.as_ref().unwrap().pool.free_slots();
    let mut runs = Vec::new();
    for attempt in 0..3 {
        // Other rows in between must leave no trace.
        if attempt == 1 {
            let noise = synthetic_streams(&model, 7777);
            for i in 0..4 {
                trunk.write_streams(&mut gpu, i, &noise).unwrap();
            }
            trunk
                .forward(&mut gpu, &chain(0, 4), RunMode::Batched)
                .unwrap();
        }
        for (i, x) in xs.iter().enumerate() {
            trunk.write_streams(&mut gpu, i as u32, x).unwrap();
        }
        trunk
            .forward(&mut gpu, &chain(0, 4), RunMode::Batched)
            .unwrap();
        runs.push(
            (0..4)
                .map(|i| trunk.read_streams(&gpu, i).unwrap())
                .collect::<Vec<_>>(),
        );
        assert_eq!(
            trunk.rows.as_ref().unwrap().pool.free_slots(),
            free_before - 4
        );
        let counters = gpu.counters.clone();
        trunk.discard();
        // Nothing ran on the device, the slots are free again, and the
        // committed state is what it was.
        assert_eq!(gpu.counters, counters);
        let r = trunk.rows.as_ref().unwrap();
        assert_eq!(r.pool.free_slots(), free_before);
        assert_state("after discard", &r.export(&gpu, 0).unwrap(), &states[0]);
        assert_state("after discard", &r.export(&gpu, 1).unwrap(), &states[1]);
    }
    for i in 0..4 {
        assert_bits(&format!("row {i}, second run"), &runs[1][i], &runs[0][i]);
        assert_bits(&format!("row {i}, third run"), &runs[2][i], &runs[0][i]);
    }
    // Closing a conversation returns its slot.
    trunk.rows.as_mut().unwrap().close(1).unwrap();
    assert_eq!(
        trunk.rows.as_ref().unwrap().pool.free_slots(),
        free_before + 1
    );
    assert!(trunk.rows.as_mut().unwrap().close(1).is_err());
    trunk.free(&mut gpu);
}

#[test]
fn state_moves_between_devices_by_export_and_import() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("state_moves_between_devices_by_export_and_import")
    else {
        return;
    };
    let model = synthetic_model(&SynthTrunk::small()).unwrap();
    let mut a = build(&mut gpu, &mut kernels, &model, 2);
    let states = warm_up(&mut gpu, &mut a, &model, 3);
    let exported = a.rows.as_ref().unwrap().export(&gpu, 2).unwrap();
    assert_state("export", &exported, &states[2]);
    // The exported layout is the one of the model specification.
    let g = SynthTrunk::small().gdp;
    assert_eq!(exported.len(), 2);
    assert_eq!(
        exported[0].z.len(),
        (g.heads * g.value_dim * g.key_dim) as usize
    );
    assert_eq!(
        exported[0].window.len(),
        ((g.taps - 1) * g.channels()) as usize
    );

    let mut b = build(&mut gpu, &mut kernels, &model, 2);
    b.rows
        .as_mut()
        .unwrap()
        .import(&mut gpu, 40, &exported)
        .unwrap();
    assert_state(
        "import",
        &b.rows.as_ref().unwrap().export(&gpu, 40).unwrap(),
        &exported,
    );
    let x = synthetic_streams(&model, 8000);
    a.write_streams(&mut gpu, 0, &x).unwrap();
    a.forward(&mut gpu, &[root(2)], RunMode::Batched).unwrap();
    b.write_streams(&mut gpu, 1, &x).unwrap();
    b.write_streams(&mut gpu, 0, &synthetic_streams(&model, 8001))
        .unwrap();
    b.open(&mut gpu, 41).unwrap();
    b.forward(&mut gpu, &[root(41), root(40)], RunMode::Batched)
        .unwrap();
    assert_bits(
        "continued after import",
        &b.read_streams(&gpu, 1).unwrap(),
        &a.read_streams(&gpu, 0).unwrap(),
    );
    // Wrong sizes are refused.
    let mut broken = exported.clone();
    broken[0].z.pop();
    assert!(
        b.rows
            .as_mut()
            .unwrap()
            .import(&mut gpu, 40, &broken)
            .is_err()
    );
    assert!(
        b.rows
            .as_mut()
            .unwrap()
            .import(&mut gpu, 40, &exported[..1])
            .is_err()
    );
    a.free(&mut gpu);
    b.free(&mut gpu);
}

/// Bytes of a matrix from its shape alone.
fn matrix_bytes(format: WeightFormat, rows: u32, cols: u32) -> u64 {
    let blocks = u64::from(cols / 32);
    let code_bytes = blocks * 32 * u64::from(format.bits()) / 8;
    let scale_bytes = match format.scale {
        Scale::None => 0,
        Scale::E8m0 => blocks.div_ceil(4) * 4,
        Scale::F32 => blocks * 4,
        Scale::E4m4 => 4 + blocks.div_ceil(4) * 4,
    };
    u64::from(rows) * (code_bytes + scale_bytes)
}

#[test]
fn counters_match_the_balance() {
    let Some((mut gpu, mut kernels)) = common::gpu("counters_match_the_balance") else {
        return;
    };
    let cfg = SynthTrunk::small();
    let model = synthetic_model(&cfg).unwrap();
    let (g, d, s) = (cfg.gdp, cfg.d, cfg.streams);
    // The balance from the shapes: every matrix once, every small tensor once.
    let gdp_matrices = matrix_bytes(cfg.gdp_format, g.proj_rows(), d)
        + matrix_bytes(cfg.gdp_format, d, g.gate_len());
    let gdp_params =
        u64::from((s + d) + g.channels() * g.taps + 2 * g.heads + g.gate_len() + 2 * s) * 4;
    let ffn_matrices =
        matrix_bytes(cfg.ffn_format, cfg.hidden, d) + matrix_bytes(cfg.ffn_format, d, cfg.hidden);
    let ffn_params = u64::from((s + d) + 2 * s) * 4;
    assert_eq!(
        matrix_bytes(WeightFormat::BF16, 18528, 3072),
        18528 * 3072 * 2
    );
    for stage in [1u32, 8] {
        let mut trunk = build(&mut gpu, &mut kernels, &model, stage);
        // M - M: four, three and four dispatches, in one submission.
        let per: Vec<u32> = trunk.info.iter().map(|i| i.dispatches).collect();
        assert_eq!(per, [4, 3, 4]);
        assert_eq!(trunk.dispatches(), 11);
        assert_eq!(trunk.submissions(), 1);
        for (info, sub) in trunk.info.iter().zip(&model.sublayers) {
            let (matrices, params) = match sub {
                HostSublayer::Gdp(_) => (gdp_matrices, gdp_params),
                HostSublayer::Dense(_) => (ffn_matrices, ffn_params),
            };
            assert_eq!(info.bytes.matrices, matrices, "{}", info.name);
            assert_eq!(info.bytes.params, params, "{}", info.name);
        }
        let total = 2 * (gdp_matrices + gdp_params) + ffn_matrices + ffn_params;
        trunk.open(&mut gpu, 0).unwrap();
        for live in [1, stage] {
            for i in 0..live {
                trunk
                    .write_streams(&mut gpu, i, &synthetic_streams(&model, 9000 + u64::from(i)))
                    .unwrap();
            }
            let before = gpu.counters.clone();
            let stats = trunk
                .forward(&mut gpu, &chain(0, live), RunMode::Measured)
                .unwrap();
            // The same bytes for one row and for a full bundle: a matrix is
            // read once per pass, not once per row.
            assert_eq!(stats.weight_bytes, total);
            assert_eq!(gpu.counters.weight_bytes - before.weight_bytes, total);
            assert_eq!(gpu.counters.dispatches - before.dispatches, 11);
            assert_eq!(gpu.counters.submissions - before.submissions, 1);
            assert_eq!(gpu.counters.passes - before.passes, 1);
            if common::timings_count(&gpu) {
                assert_eq!(stats.over_budget, 0);
            }
            trunk.discard();
        }
        trunk.free(&mut gpu);
    }
}

#[test]
fn buffer_boundaries_split_submissions_and_free_parameters_change_no_bit() {
    let Some((mut gpu, mut kernels)) =
        common::gpu("buffer_boundaries_split_submissions_and_free_parameters_change_no_bit")
    else {
        return;
    };
    let model = synthetic_model(&SynthTrunk::small()).unwrap();
    let xs: Vec<Vec<f32>> = (0..2)
        .map(|c| synthetic_streams(&model, 9500 + c))
        .collect();
    let run = |gpu: &mut Gpu,
               kernels: &mut Kernels,
               model: &TrunkModel,
               opts: &TrunkOptions,
               cost: &CostModel| {
        let mut trunk = Trunk::build(gpu, kernels, model, opts, cost).unwrap();
        trunk.open(gpu, 0).unwrap();
        for (i, x) in xs.iter().enumerate() {
            trunk.write_streams(gpu, i as u32, x).unwrap();
        }
        let stats = trunk.forward(gpu, &chain(0, 2), RunMode::Measured).unwrap();
        let out: Vec<Vec<f32>> = (0..2)
            .map(|i| trunk.read_streams(gpu, i).unwrap())
            .collect();
        let state = trunk.rows.as_ref().unwrap().export_row(gpu, 1).unwrap();
        let shape = (trunk.dispatches(), trunk.submissions());
        trunk.free(gpu);
        (out, state, shape, stats)
    };
    let opts = TrunkOptions::new(2);
    let (base, base_state, shape, _) =
        run(&mut gpu, &mut kernels, &model, &opts, &CostModel::default());
    assert_eq!(shape, (11, 1));

    // Matrices cut at buffer boundaries: more dispatches, same bits.
    let mut cut = opts;
    cut.chunk_limit = Some(128 << 10);
    let (out, state, shape, _) = run(&mut gpu, &mut kernels, &model, &cut, &CostModel::default());
    assert!(shape.0 > 11, "{shape:?}");
    assert_eq!(shape.1, 1);
    for i in 0..2 {
        assert_bits(&format!("cut buffers, row {i}"), &out[i], &base[i]);
    }
    assert_state("cut buffers", &state, &base_state);

    // A device assumed to be very slow: the pass is split into submissions
    // below the budget, same bits.
    let slow = CostModel {
        weight_bytes_per_s: 160e3,
        seconds_per_dispatch: 0.0,
    };
    let (out, state, shape, stats) = run(&mut gpu, &mut kernels, &model, &opts, &slow);
    assert!(shape.1 >= 8, "{shape:?}");
    assert_eq!(stats.submissions as usize, shape.1);
    for i in 0..2 {
        assert_bits(&format!("split submissions, row {i}"), &out[i], &base[i]);
    }
    assert_state("split submissions", &state, &base_state);

    // Stagger, read-ahead, grid width and upload mode.
    let mut free = model.clone();
    free.plans.input.stagger = 5;
    free.plans.input.ahead = 3;
    free.plans.input.grid_width = 3;
    free.plans.wo.stagger = 3;
    free.plans.wo.ahead = 2;
    free.plans.wo.grid_width = 64;
    free.plans.w2.stagger = 1;
    free.plans.w2.ahead = 4;
    free.plans.w2.grid_width = 1;
    let mut gpu_copy = opts;
    gpu_copy.upload = moe_vk::UploadMode::GpuCopy;
    let (out, state, _, _) = run(
        &mut gpu,
        &mut kernels,
        &free,
        &gpu_copy,
        &CostModel::default(),
    );
    for i in 0..2 {
        assert_bits(&format!("free parameters, row {i}"), &out[i], &base[i]);
    }
    assert_state("free parameters", &state, &base_state);

    // The summation parameters are not free: they are part of the kernel's
    // definition and do change bits.
    let mut other = model.clone();
    other.plans.input.group_rows = 32;
    let (out, _, _, _) = run(&mut gpu, &mut kernels, &other, &opts, &CostModel::default());
    assert!(!bits_equal(&out[0], &base[0]));
}

#[test]
fn self_test_and_short_measurement_run() {
    let Some((mut gpu, mut kernels)) = common::gpu("self_test_and_short_measurement_run") else {
        return;
    };
    let checks = moe_vk::trunk_selftest::self_test(&mut gpu, &mut kernels, false);
    let failed: Vec<_> = checks.iter().filter(|c| !c.ok).collect();
    assert!(failed.is_empty(), "{failed:?}");
    // 13 probe functions, 4 stages x 3 checks, and 3 checks in a second format.
    assert_eq!(checks.len(), 13 + 12 + 3);
    // The twin comparisons found every value bit-equal on this device.
    for c in checks.iter().filter(|c| c.name.ends_with("/cpu")) {
        assert_eq!(c.bit_equal_cpu, c.values, "{}", c.name);
    }
    let rows = moe_vk::trunk_selftest::measure_trunk(
        &mut gpu,
        &mut kernels,
        &SynthTrunk::small(),
        "small",
        2,
        &CostModel::default(),
    )
    .unwrap();
    assert_eq!(
        rows.iter().map(|m| m.stage).collect::<Vec<_>>(),
        vec![1, 2, 4, 8]
    );
    for m in &rows {
        assert_eq!((m.dispatches, m.submissions), (11, 1), "{}", m.kernel);
        assert!(m.gb_per_s > 0.0);
        if common::timings_count(&gpu) {
            assert_eq!(m.over_budget, 0);
            assert!(m.longest_submission_s < gpu.config().budget_s);
        }
    }
    // The same bytes at every stage: a matrix is read once per pass.
    assert!(rows.iter().all(|m| m.weight_bytes == rows[0].weight_bytes));
}
