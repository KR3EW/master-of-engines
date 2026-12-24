//! Sparse attention (with the indexer actually selecting on 2304 tokens)
//! and the MTP block against the golden values of both tiny checkpoints.

mod attn_support;
mod common;

use attn_support::{Checkpoint, Golden, Model, TOLERANCE, deviation};
use moe_core::{Backend, PassOptions, Row, RowRequest};
use moe_ref::{RefBackend, RefModel, WeightMode};
use moe_vk::attn::{AttnOp, AttnSpec, MatRef, reference};
use moe_vk::head::{Head, HeadMethod, HeadSpec, SampleSpec};
use moe_vk::kvstore::{KvStore, StorePrecision, StoreRow, StoreShape};
use moe_vk::mtp::{HiddenSource, MtpOp, MtpRegion, MtpSpec};
use moe_vk::{Arena, ArenaPlan, BufferId, CostModel, Gpu, Kernels, RowPlan, RunMode, UploadMode};
use std::path::Path;

fn chain(conv: u64, n: usize) -> Vec<StoreRow> {
    (0..n)
        .map(|j| StoreRow {
            conversation: conv,
            parent: if j == 0 { None } else { Some(j as u32 - 1) },
        })
        .collect()
}

fn store(gpu: &mut Gpu, key_dim: u32, idx_dim: u32) -> KvStore {
    KvStore::new(
        gpu,
        StoreShape {
            key_dim,
            idx_dim,
            page_tokens: 256,
            pages_per_buffer: 4,
            max_rows: 8,
            precision: StorePrecision::F32,
        },
    )
    .unwrap()
}

/// Inputs and outputs of the attention sublayer for a token sequence, from
/// the scalar reference backend.
fn reference_trace(dir: &Path, tokens: &[u32], position: usize) -> (Vec<f32>, Vec<f32>) {
    let model = RefModel::load(dir, WeightMode::Fp8).expect("reference model");
    let mut backend = RefBackend::new(model);
    backend.open(1).unwrap();
    backend.set_trace(true);
    for (i, part) in tokens.chunks(8).enumerate() {
        let rows: Vec<RowRequest> = part
            .iter()
            .enumerate()
            .map(|(j, token)| RowRequest {
                row: Row {
                    conversation: 1,
                    position: (i * 8 + j) as u64,
                    parent: (j > 0).then(|| j as u32 - 1),
                },
                token: *token,
                logits: false,
            })
            .collect();
        backend
            .forward(&rows, &PassOptions::default())
            .expect("forward");
        let all: Vec<u32> = (0..part.len() as u32).collect();
        backend.commit(&all).expect("commit");
    }
    let mut trace = backend.take_trace();
    (
        trace
            .floats
            .remove(&format!("read.{position}"))
            .expect("traced read"),
        trace
            .floats
            .remove(&format!("update.{position}"))
            .expect("traced update"),
    )
}

struct Attn<'a> {
    gpu: &'a mut Gpu,
    kernels: &'a mut Kernels,
    arena: &'a Arena,
    store: KvStore,
    op: AttnOp,
    x: BufferId,
    y: BufferId,
}

struct Run {
    out: Vec<f32>,
    /// Selections of the rows whose context exceeded top-k.
    selections: Vec<Vec<u32>>,
    last_scores: Vec<f32>,
    twin_rows: usize,
    twin_values: usize,
    twin_equal: usize,
    dispatches: (u32, u32),
    keys_scored: u64,
}

/// Feeds the rows of `a` (one per position) through the sublayer in chains
/// of eight and compares rows chosen by `twin` bit by bit with the host
/// twin of the kernels.
fn run(r: &mut Attn<'_>, model: &Model, conv: u64, a: &[f32], twin: impl Fn(usize) -> bool) -> Run {
    let s = model.attn_shape;
    let d = s.dim as usize;
    let t = a.len() / d;
    let (da, di) = (s.head_dim as usize, s.idx_dim as usize);
    let (mut ck, mut cv, mut cki) = (Vec::new(), Vec::new(), Vec::new());
    let mut res = Run {
        out: Vec::with_capacity(a.len()),
        selections: Vec::new(),
        last_scores: Vec::new(),
        twin_rows: 0,
        twin_values: 0,
        twin_equal: 0,
        dispatches: (u32::MAX, 0),
        keys_scored: 0,
    };
    for start in (0..t).step_by(8) {
        let n = 8.min(t - start);
        r.gpu
            .write_f32(r.x, 0, &a[start * d..(start + n) * d])
            .unwrap();
        let pass =
            r.op.run(
                r.gpu,
                r.kernels,
                r.arena,
                &mut r.store,
                &chain(conv, n),
                RunMode::Batched,
            )
            .unwrap();
        assert_eq!(pass.indexer_bytes, pass.indexer_bytes_expected);
        res.dispatches = (
            res.dispatches.0.min(pass.stats.dispatches),
            res.dispatches.1.max(pass.stats.dispatches),
        );
        res.keys_scored += pass.keys_scored;
        let ys = r.gpu.read_f32(r.y, 0, n * d).unwrap();
        for j in 0..n {
            let pos = start + j;
            let ctx = (pos + 1) as u32;
            let sel = r.op.read_selection(r.gpu, j as u32, ctx).unwrap();
            let (k, v, ki) = r.store.read_pending(r.gpu, j as u32).unwrap();
            if twin(pos) {
                let want = reference(
                    &model.attn,
                    &s,
                    RowPlan::WIDE,
                    &a[pos * d..(pos + 1) * d],
                    &ck,
                    &cv,
                    &cki,
                );
                assert_eq!(sel, want.selection, "selection at position {pos}");
                for (got, exp) in [
                    (&ys[j * d..(j + 1) * d], &want.m),
                    (&k[..], &want.k),
                    (&v[..], &want.v),
                    (&ki[..], &want.ki),
                ] {
                    res.twin_values += got.len();
                    res.twin_equal += got
                        .iter()
                        .zip(exp.iter())
                        .filter(|(a, b)| a.to_bits() == b.to_bits())
                        .count();
                    assert!(
                        deviation(got, exp) < 1e-5,
                        "position {pos} against the host twin"
                    );
                }
                res.twin_rows += 1;
            }
            if ctx > s.topk {
                res.selections.push(sel);
                if pos + 1 == t {
                    res.last_scores = r.op.read_scores(r.gpu, j as u32, ctx).unwrap();
                }
            }
            ck.extend_from_slice(&k);
            cv.extend_from_slice(&v);
            cki.extend_from_slice(&ki);
        }
        res.out.extend_from_slice(&ys);
        let all: Vec<u32> = (0..n as u32).collect();
        r.store.commit(r.gpu, &all).unwrap();
    }
    assert_eq!((ck.len() / da, cki.len() / di), (t, t));
    res
}

fn check(cp: Checkpoint) {
    let test = format!("attention and MTP, {}", cp.name());
    let Some(dir) = cp.dir(&test) else { return };
    let Some((mut gpu, mut kernels)) = common::gpu(&test) else {
        return;
    };
    let model = Model::load(&dir);
    let golden = Golden::open(cp);
    let p = model.attn_position;
    let s = model.attn_shape;
    let d = s.dim as usize;

    let mut plan = ArenaPlan::for_device(gpu.caps()).unwrap();
    let at = model.attn.place(&mut plan, "attn").unwrap();
    let emb = MatRef::place(&mut plan, "embedding", &model.embedding).unwrap();
    let out = MatRef::place(&mut plan, "output", &model.head).unwrap();
    let mp = model.mtp.place(&mut plan).unwrap();
    let mut arena = Arena::create(&mut gpu, plan).unwrap();
    model
        .attn
        .upload(&mut gpu, &mut kernels, &mut arena, &at, UploadMode::Direct)
        .unwrap();
    arena
        .upload(
            &mut gpu,
            &mut kernels,
            emb.placement,
            &model.embedding.bytes(),
            UploadMode::Direct,
        )
        .unwrap();
    arena
        .upload(
            &mut gpu,
            &mut kernels,
            out.placement,
            &model.head.bytes(),
            UploadMode::Direct,
        )
        .unwrap();
    model
        .mtp
        .upload(&mut gpu, &mut kernels, &mut arena, &mp, UploadMode::Direct)
        .unwrap();
    let cost = CostModel::default();

    // ---- Attention sublayer of the trunk.
    let x = gpu.create_buffer(8 * d as u64 * 4).unwrap();
    let y = gpu.create_buffer(8 * d as u64 * 4).unwrap();
    let st = store(&mut gpu, s.head_dim, s.idx_dim);
    let op = AttnOp::new(
        &mut gpu,
        &mut kernels,
        &arena,
        &st,
        AttnSpec {
            shape: s,
            weights: at,
            norms: model.attn.norms.clone(),
            stage: 8,
            max_context: 4096,
            plan: RowPlan::WIDE,
            strict: true,
            x,
            x_base: 0,
            y,
            y_base: 0,
        },
        &cost,
    )
    .unwrap();
    let mut rig = Attn {
        gpu: &mut gpu,
        kernels: &mut kernels,
        arena: &arena,
        store: st,
        op,
        x,
        y,
    };

    // 64 tokens: everything is selected; inputs and outputs are golden.
    rig.store.open(1).unwrap();
    let a = golden.f32(&format!("fp8.s64.read.{p}"));
    let r64 = run(&mut rig, &model, 1, &a, |_| true);
    let dev_update = deviation(&r64.out, &golden.f32(&format!("fp8.s64.update.{p}")));
    let exp = rig.store.export(rig.gpu, 1).unwrap();
    let dev_k = deviation(&exp.k, &golden.f32(&format!("fp8.s64.kv_k.{p}")));
    let dev_v = deviation(&exp.v, &golden.f32(&format!("fp8.s64.kv_v.{p}")));
    let dev_ki = deviation(&exp.ki, &golden.f32(&format!("fp8.s64.indexer_k.{p}")));
    println!(
        "{}: s64 attention: update {dev_update:.2e}, K {dev_k:.2e}, V {dev_v:.2e}, indexer keys {dev_ki:.2e} of rms; {} of {} values bit-identical to the host twin; {} live dispatches",
        cp.name(),
        r64.twin_equal,
        r64.twin_values,
        r64.dispatches.1
    );
    assert!(dev_update < TOLERANCE && dev_k < TOLERANCE && dev_v < TOLERANCE && dev_ki < TOLERANCE);
    assert_eq!(
        r64.keys_scored, 0,
        "nothing is scored while everything is selected"
    );
    rig.store.close(1).unwrap();

    // 2304 tokens: the indexer selects for the last 256 positions.
    let tokens = golden.tokens("s2304");
    let (read, update) = reference_trace(&dir, &tokens, p);
    rig.store.open(2).unwrap();
    let long = run(&mut rig, &model, 2, &read, |pos| {
        !(48..2040).contains(&pos) || pos % 97 == 0
    });
    let dev_scores = deviation(
        &long.last_scores,
        &golden.f32(&format!("fp8.s2304.indexer_scores_last.{p}")),
    );
    let counts = golden.i32(&format!("fp8.s2304.indexer_excluded_counts.{p}"));
    let flat = golden.i32(&format!("fp8.s2304.indexer_excluded.{p}"));
    let gaps = golden.f32(&format!("fp8.s2304.indexer_boundary_gap.{p}"));
    assert_eq!(long.selections.len(), counts.len());
    let (mut at_flat, mut decisive, mut wrong, mut ties, mut fragile, mut fragile_differ) =
        (0, 0, 0, 0, 0, 0);
    // Rows whose selection hangs on rounding may differ; their output then
    // differs too and is left out of the comparison of the outputs.
    let mut mine = long.out.clone();
    for (i, sel) in long.selections.iter().enumerate() {
        let n = s.topk as usize + 1 + i;
        let mut chosen = vec![false; n];
        for q in sel {
            chosen[*q as usize] = true;
        }
        assert_eq!(sel.len(), s.topk as usize);
        let excluded: Vec<i32> = (0..n as i32).filter(|q| !chosen[*q as usize]).collect();
        let want = &flat[at_flat..at_flat + counts[i] as usize];
        at_flat += counts[i] as usize;
        if gaps[i] == 0.0 {
            ties += 1;
        }
        if gaps[i] == 0.0 || gaps[i] >= 1e-4 {
            decisive += 1;
            wrong += usize::from(excluded != want);
        } else {
            fragile += 1;
            if excluded != want {
                fragile_differ += 1;
                let pos = s.topk as usize + i;
                mine[pos * d..(pos + 1) * d].copy_from_slice(&update[pos * d..(pos + 1) * d]);
            }
        }
    }
    let dev_long = deviation(&mine, &update);
    println!(
        "{}: s2304 attention: update {dev_long:.2e}, scores {dev_scores:.2e} of rms; selection: {decisive} decisive rows ({ties} exact ties) with {wrong} mismatches, {fragile} near-tie rows with {fragile_differ} mismatches; {} of {} values of {} rows bit-identical to the host twin; live dispatches {} to {}; {} indexer keys read, {} pool buffers",
        cp.name(),
        long.twin_equal,
        long.twin_values,
        long.twin_rows,
        long.dispatches.0,
        long.dispatches.1,
        long.keys_scored,
        rig.store.buffers()
    );
    assert!(dev_long < TOLERANCE && dev_scores < TOLERANCE);
    assert_eq!(
        wrong, 0,
        "indexer selection differs from the golden one in a decisive row"
    );
    // Bytes: every selecting position reads all keys of its context once
    // per pass (shared by the rows of the pass).
    let mut expected = 0u64;
    for start in (0..tokens.len()).step_by(8) {
        if start + 8 > s.topk as usize {
            let selecting = (start..start + 8)
                .filter(|q| q + 1 > s.topk as usize)
                .count();
            let first = 8 - selecting;
            // committed keys once, pending paths per selecting row
            expected += start as u64 + (first..8).map(|j| j as u64 + 1).sum::<u64>();
        }
    }
    assert_eq!(long.keys_scored, expected);
    rig.store.close(2).unwrap();
    let Attn { store: st, op, .. } = rig;
    op.free(&mut gpu);
    st.free(&mut gpu);

    // ---- MTP block.
    let ms = model.mtp_attn_shape;
    let mut mstore = store(&mut gpu, ms.head_dim, ms.idx_dim);
    let mut mtp = MtpOp::new(
        &mut gpu,
        &mut kernels,
        &arena,
        &mstore,
        MtpSpec {
            shape: model.mtp_shape,
            attn: ms,
            weights: mp,
            embedding: emb,
            gains: model.mtp.gains.clone(),
            attn_norms: model.mtp.attn.norms.clone(),
            router_bias: model.mtp.router_bias.clone(),
            stage: 8,
            max_context: 4096,
            strict: true,
        },
        &cost,
    )
    .unwrap();
    assert!(
        mtp.stages_without_barrier().is_empty(),
        "{:?}",
        mtp.stages_without_barrier()
    );
    let (hx, hbase) = mtp.head_input();
    let mut head = Head::new(
        &mut gpu,
        &mut kernels,
        &arena,
        HeadSpec {
            exact: out,
            lowres: None,
            eps: Vec::new(),
            stage: 1,
            cap: 256,
            strict: true,
            x: hx,
            x_base: hbase,
            screen: None,
            rank: false,
        },
        &cost,
    )
    .unwrap();
    let (hin, hin_base) = mtp.hidden_input();
    let e = model.mtp_shape.experts as usize;
    for (conv, seq) in ["s3", "s8", "s64"].iter().enumerate() {
        let conv = 10 + conv as u64;
        let tokens = golden.tokens(seq);
        let hidden = golden.f32(&format!("fp8.{seq}.hidden"));
        let t = tokens.len();
        mstore.open(conv).unwrap();
        let (mut ctx, mut x0, mut after, mut ffn, mut keys, mut topk) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
        let mut dispatches = 0;
        for start in (0..t - 1).step_by(8) {
            let n = 8.min(t - 1 - start);
            // Pairs: the embedding of token i+1 with the hidden state of position i.
            gpu.write_f32(
                hin,
                u64::from(hin_base),
                &hidden[start * d..(start + n) * d],
            )
            .unwrap();
            let pass = mtp
                .step(
                    &mut gpu,
                    &mut kernels,
                    &arena,
                    &mut mstore,
                    &chain(conv, n),
                    &tokens[start + 1..start + 1 + n],
                    HiddenSource::Input,
                    RunMode::Batched,
                )
                .unwrap();
            dispatches = pass.dispatches;
            for j in 0..n as u32 {
                ctx.extend(mtp.read(&gpu, MtpRegion::HiddenOut, j).unwrap());
                x0.extend(mtp.read(&gpu, MtpRegion::X0, j).unwrap());
                after.extend(mtp.read(&gpu, MtpRegion::AfterAttention, j).unwrap());
                let routed = mtp.read(&gpu, MtpRegion::Routed, j).unwrap();
                let shared = mtp.read(&gpu, MtpRegion::Shared, j).unwrap();
                ffn.extend(routed.iter().zip(&shared).map(|(a, b)| a + b));
            }
            keys.extend_from_slice(&pass.router_keys);
            topk.extend(pass.chosen.iter().map(|c| *c as i32));
            let all: Vec<u32> = (0..n as u32).collect();
            mstore.commit(&mut gpu, &all).unwrap();
        }
        let dev_ctx = deviation(&ctx, &golden.f32(&format!("fp8.{seq}.mtp.context_hidden")));
        assert!(dev_ctx < TOLERANCE, "{seq}: MTP context {dev_ctx:e}");
        let mut inner = String::new();
        if *seq == "s64" {
            let devs = [
                deviation(&x0, &golden.f32("fp8.s64.mtp.x0")),
                deviation(&after, &golden.f32("fp8.s64.mtp.after_attention")),
                deviation(&ffn, &golden.f32("fp8.s64.mtp.ffn_out")),
                deviation(&keys, &golden.f32("fp8.s64.mtp.router_keys")),
            ];
            assert!(devs.iter().all(|v| *v < TOLERANCE), "{devs:?}");
            assert_eq!(
                topk,
                golden.i32("fp8.s64.mtp.router_topk"),
                "MTP expert choice"
            );
            assert_eq!(keys.len(), (t - 1) * e);
            inner = format!(
                "; x0 {:.2e}, after attention {:.2e}, MoE output {:.2e}, router keys {:.2e}, expert choice identical",
                devs[0], devs[1], devs[2], devs[3]
            );
        }
        // Draft: three greedy steps after the last position.
        let want = golden.i32(&format!("fp8.{seq}.mtp.draft_tokens"));
        let want_hidden = golden.f32(&format!("fp8.{seq}.mtp.draft_hidden"));
        let greedy = [SampleSpec::greedy(); 3];
        gpu.write_f32(hin, u64::from(hin_base), &hidden[(t - 1) * d..])
            .unwrap();
        let draft = mtp
            .draft(
                &mut gpu,
                &mut kernels,
                &arena,
                &mut mstore,
                &mut head,
                conv,
                want[0] as u32,
                &greedy,
                HeadMethod::Full,
                &[],
                RunMode::Batched,
            )
            .unwrap();
        let got: Vec<i32> = draft.iter().map(|t| t.token as i32).collect();
        assert_eq!(got, want[1..], "{seq}: draft tokens");
        let last = mtp.read(&gpu, MtpRegion::HiddenOut, 0).unwrap();
        let dev_draft = deviation(&last, &want_hidden[2 * d..]);
        assert!(dev_draft < TOLERANCE, "{seq}: draft hidden {dev_draft:e}");
        assert!(
            draft
                .iter()
                .all(|t| t.confidence > 0.0 && t.confidence <= 1.0)
        );
        assert_eq!(
            mstore.len(conv),
            Some(t as u64 - 1),
            "drafting leaves the store as it was"
        );
        // The cheap draft head: a short list that happens to hold the tokens.
        let mut list: Vec<u32> = (0..200).collect();
        list.extend(want.iter().map(|t| *t as u32));
        list.sort_unstable();
        list.dedup();
        gpu.write_f32(hin, u64::from(hin_base), &hidden[(t - 1) * d..])
            .unwrap();
        let cheap = mtp
            .draft(
                &mut gpu,
                &mut kernels,
                &arena,
                &mut mstore,
                &mut head,
                conv,
                want[0] as u32,
                &greedy,
                HeadMethod::Shortlist,
                &list,
                RunMode::Batched,
            )
            .unwrap();
        assert_eq!(
            cheap.iter().map(|t| t.token as i32).collect::<Vec<_>>(),
            want[1..]
        );
        println!(
            "{}: {seq} MTP: context hidden {dev_ctx:.2e}, last draft hidden {dev_draft:.2e} of rms, draft tokens identical (confidence {:?}){inner}; {dispatches} live dispatches per step without the head",
            cp.name(),
            draft.iter().map(|t| t.confidence).collect::<Vec<_>>()
        );
        mstore.close(conv).unwrap();
    }
    head.free(&mut gpu);
    mtp.free(&mut gpu);
    mstore.free(&mut gpu);
}

#[test]
fn tiny_attention_and_mtp_match_the_golden_values() {
    check(Checkpoint::Tiny);
}

#[test]
fn tiny_x32_attention_and_mtp_match_the_golden_values() {
    check(Checkpoint::TinyX32);
}
