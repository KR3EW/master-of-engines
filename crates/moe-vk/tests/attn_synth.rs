//! Sparse attention sublayer and its store against the scalar reference,
//! with synthetic weights: bundles of 1 to 8 rows, chains, trees, selection
//! with ties, pages shared between conversations, export and import.

mod common;

use moe_vk::attn::{AttnOp, AttnShape, AttnSpec, AttnWeights, RefRow, reference};
use moe_vk::kvstore::{KvStore, StoreExport, StorePrecision, StoreRow, StoreShape};
use moe_vk::synth::{random_matrix, random_vec};
use moe_vk::{
    Arena, ArenaPlan, BufferId, CostModel, Gpu, Kernels, RowPlan, RunMode, UploadMode, WeightFormat,
};

const SHAPE: AttnShape = AttnShape {
    dim: 64,
    heads: 2,
    head_dim: 256,
    idx_heads: 4,
    idx_dim: 32,
    topk: 128,
    idx_eps: 1e-6,
};

fn weights(seed: u64) -> AttnWeights {
    let s = SHAPE;
    let mut norms = Vec::new();
    for (i, n) in [s.dim, s.dim, s.idx_dim, s.idx_dim].into_iter().enumerate() {
        let v = random_vec(n as usize, 0.5, seed + 10 + i as u64);
        // Gains around one, biases around zero.
        norms.extend(v.iter().map(|x| if i % 2 == 0 { 1.0 + x } else { *x }));
    }
    AttnWeights {
        qkv: random_matrix(WeightFormat::FP8, (s.heads + 2) * s.head_dim, s.dim, seed),
        idx_kw: random_matrix(WeightFormat::BF16, s.idx_dim + s.idx_heads, s.dim, seed + 1),
        idx_q: random_matrix(WeightFormat::FP8, s.idx_heads * s.idx_dim, s.dim, seed + 2),
        wo: random_matrix(WeightFormat::FP8, s.dim, s.heads * s.head_dim, seed + 3),
        norms,
    }
}

struct Rig {
    gpu: Gpu,
    kernels: Kernels,
    arena: Arena,
    store: KvStore,
    op: AttnOp,
    w: AttnWeights,
    x: BufferId,
    y: BufferId,
}

fn rig(test: &str, stage: u32, pages_per_buffer: u32) -> Option<Rig> {
    rig_with(test, stage, pages_per_buffer, &CostModel::default())
}

fn rig_with(test: &str, stage: u32, pages_per_buffer: u32, cost: &CostModel) -> Option<Rig> {
    let (mut gpu, mut kernels) = common::gpu(test)?;
    let w = weights(77);
    w.check(&SHAPE).unwrap();
    let mut plan = ArenaPlan::for_device(gpu.caps()).unwrap();
    let at = w.place(&mut plan, "attn").unwrap();
    let mut arena = Arena::create(&mut gpu, plan).unwrap();
    w.upload(&mut gpu, &mut kernels, &mut arena, &at, UploadMode::Direct)
        .unwrap();
    let store = KvStore::new(
        &mut gpu,
        StoreShape {
            key_dim: SHAPE.head_dim,
            idx_dim: SHAPE.idx_dim,
            page_tokens: 64,
            pages_per_buffer,
            max_rows: 8,
            precision: StorePrecision::F32,
        },
    )
    .unwrap();
    let x = gpu.create_buffer(8 * u64::from(SHAPE.dim) * 4).unwrap();
    let y = gpu.create_buffer(8 * u64::from(SHAPE.dim) * 4).unwrap();
    let op = AttnOp::new(
        &mut gpu,
        &mut kernels,
        &arena,
        &store,
        AttnSpec {
            shape: SHAPE,
            weights: at,
            norms: w.norms.clone(),
            stage,
            max_context: 1024,
            plan: RowPlan::WIDE,
            strict: true,
            x,
            x_base: 0,
            y,
            y_base: 0,
        },
        cost,
    )
    .unwrap();
    Some(Rig {
        gpu,
        kernels,
        arena,
        store,
        op,
        w,
        x,
        y,
    })
}

/// Input of position `t`: only 40 distinct vectors, so that later positions
/// meet groups of identical indexer keys (exact ties).
fn input(t: usize) -> Vec<f32> {
    random_vec(SHAPE.dim as usize, 1.0, 1000 + (t % 40) as u64)
}

#[derive(Default)]
struct Ctx {
    k: Vec<f32>,
    v: Vec<f32>,
    ki: Vec<f32>,
}

impl Ctx {
    fn push(&mut self, r: &RefRow) {
        self.k.extend_from_slice(&r.k);
        self.v.extend_from_slice(&r.v);
        self.ki.extend_from_slice(&r.ki);
    }
}

#[derive(Default)]
struct Tally {
    values: usize,
    bit_equal: usize,
    worst: f64,
}

impl Tally {
    fn add(&mut self, got: &[f32], want: &[f32], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}");
        let rms = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len() as f64)
            .sqrt()
            .max(1e-30);
        for (g, w) in got.iter().zip(want) {
            self.values += 1;
            if g.to_bits() == w.to_bits() {
                self.bit_equal += 1;
            }
            let d = (f64::from(*g) - f64::from(*w)).abs() / rms;
            assert!(d < 1e-4, "{what}: {g} against {w}");
            self.worst = self.worst.max(d);
        }
    }
}

/// Runs `tokens` positions in bundles of the given sizes (chains) and
/// checks every row against the reference. Returns the outputs.
fn run_chain(rig: &mut Rig, conv: u64, tokens: usize, bundles: &[usize]) -> (Vec<f32>, Tally) {
    let d = SHAPE.dim as usize;
    let mut ctx = Ctx::default();
    let mut out = Vec::new();
    let mut tally = Tally::default();
    let (mut t, mut b) = (0, 0);
    let mut selecting = 0;
    while t < tokens {
        let r = bundles[b % bundles.len()].min(tokens - t);
        b += 1;
        let mut xs = Vec::new();
        for j in 0..r {
            xs.extend(input(t + j));
        }
        rig.gpu.write_f32(rig.x, 0, &xs).unwrap();
        let rows: Vec<StoreRow> = (0..r)
            .map(|j| StoreRow {
                conversation: conv,
                parent: if j == 0 { None } else { Some(j as u32 - 1) },
            })
            .collect();
        let pass = rig
            .op
            .run(
                &mut rig.gpu,
                &mut rig.kernels,
                &rig.arena,
                &mut rig.store,
                &rows,
                RunMode::Batched,
            )
            .unwrap();
        assert_eq!(
            pass.keys_scored * 4 * u64::from(SHAPE.idx_dim),
            pass.indexer_bytes_expected
        );
        selecting += pass.selecting;
        let ys = rig.gpu.read_f32(rig.y, 0, r * d).unwrap();
        for j in 0..r {
            let want = reference(
                &rig.w,
                &SHAPE,
                RowPlan::WIDE,
                &xs[j * d..(j + 1) * d],
                &ctx.k,
                &ctx.v,
                &ctx.ki,
            );
            let n = (t + j + 1) as u32;
            let sel = rig.op.read_selection(&rig.gpu, j as u32, n).unwrap();
            assert_eq!(sel, want.selection, "selection at position {}", t + j);
            if n > SHAPE.topk {
                let scores = rig.op.read_scores(&rig.gpu, j as u32, n).unwrap();
                tally.add(&scores, &want.scores, "scores");
            }
            let (k, v, ki) = rig.store.read_pending(&rig.gpu, j as u32).unwrap();
            tally.add(&k, &want.k, "key");
            tally.add(&v, &want.v, "value");
            tally.add(&ki, &want.ki, "indexer key");
            tally.add(
                &rig.op.read_mixed(&rig.gpu, j as u32).unwrap(),
                &want.mixed,
                "mixed",
            );
            tally.add(&ys[j * d..(j + 1) * d], &want.m, "output");
            ctx.push(&want);
        }
        out.extend_from_slice(&ys);
        let all: Vec<u32> = (0..r as u32).collect();
        rig.store.commit(&mut rig.gpu, &all).unwrap();
        t += r;
    }
    assert_eq!(rig.store.len(conv), Some(tokens as u64));
    if tokens > SHAPE.topk as usize {
        assert!(selecting > 0);
    }
    // The store holds what the reference computed.
    let exp = rig.store.export(&rig.gpu, conv).unwrap();
    tally.add(&exp.k, &ctx.k, "stored keys");
    tally.add(&exp.v, &ctx.v, "stored values");
    tally.add(&exp.ki, &ctx.ki, "stored indexer keys");
    (out, tally)
}

#[test]
fn bundles_match_the_reference_and_single_rows() {
    let Some(mut a) = rig("attn bundles", 8, 2) else {
        return;
    };
    a.store.open(1).unwrap();
    let tokens = 330;
    let (bundled, tally) = run_chain(&mut a, 1, tokens, &[8, 1, 4, 2, 3, 8, 8, 5, 7]);
    println!(
        "attention, bundles: {} of {} values bit-identical to the reference, worst deviation {:.2e} of rms; {} pool buffers",
        tally.bit_equal,
        tally.values,
        tally.worst,
        a.store.buffers()
    );
    assert!(a.store.buffers() >= 3, "the pool must have grown");
    // The same sequence one row at a time, on a row-stage-1 program and a
    // different page layout: identical bits.
    let Some(mut b) = rig("attn single", 1, 16) else {
        return;
    };
    b.store.open(9).unwrap();
    let (single, _) = run_chain(&mut b, 9, tokens, &[1]);
    assert_eq!(bundled.len(), single.len());
    let same = bundled
        .iter()
        .zip(&single)
        .filter(|(x, y)| x.to_bits() == y.to_bits())
        .count();
    assert_eq!(
        same,
        bundled.len(),
        "rows in a bundle differ from single rows"
    );
    let (ea, eb) = (
        a.store.export(&a.gpu, 1).unwrap(),
        b.store.export(&b.gpu, 9).unwrap(),
    );
    assert_eq!(ea, eb);
}

#[test]
fn trees_and_several_conversations_share_a_pass() {
    let Some(mut rig) = rig("attn tree", 8, 8) else {
        return;
    };
    let d = SHAPE.dim as usize;
    rig.store.open(1).unwrap();
    rig.store.open(2).unwrap();
    // Conversation 1 gets 150 tokens (selection active), conversation 2 stays short.
    let (_, _) = run_chain(&mut rig, 1, 150, &[8]);
    let (_, _) = run_chain(&mut rig, 2, 5, &[2]);
    let base1 = rig.store.export(&rig.gpu, 1).unwrap();
    let base2 = rig.store.export(&rig.gpu, 2).unwrap();
    // Rows: 0 conv 1 root, 1 child of 0, 2 conv 2 root, 3 second child of 0,
    // 4 child of 1, 5 child of 2.
    let parents: [(u64, Option<u32>); 6] = [
        (1, None),
        (1, Some(0)),
        (2, None),
        (1, Some(0)),
        (1, Some(1)),
        (2, Some(2)),
    ];
    let mut xs = Vec::new();
    for j in 0..6 {
        xs.extend(random_vec(d, 1.0, 5000 + j));
    }
    rig.gpu.write_f32(rig.x, 0, &xs).unwrap();
    let rows: Vec<StoreRow> = parents
        .iter()
        .map(|(c, p)| StoreRow {
            conversation: *c,
            parent: *p,
        })
        .collect();
    let pass = rig
        .op
        .run(
            &mut rig.gpu,
            &mut rig.kernels,
            &rig.arena,
            &mut rig.store,
            &rows,
            RunMode::Measured,
        )
        .unwrap();
    assert_eq!(pass.selecting, 4);
    assert_eq!(
        pass.keys_scored * 4 * u64::from(SHAPE.idx_dim),
        pass.indexer_bytes_expected
    );
    // Committed keys are read once for the four rows of conversation 1.
    assert_eq!(pass.keys_scored, 150 + 1 + 2 + 2 + 3);
    let ys = rig.gpu.read_f32(rig.y, 0, 6 * d).unwrap();
    let mut refs: Vec<RefRow> = Vec::new();
    let mut tally = Tally::default();
    for (j, (conv, parent)) in parents.iter().enumerate() {
        let base = if *conv == 1 { &base1 } else { &base2 };
        let mut ctx = Ctx {
            k: base.k.clone(),
            v: base.v.clone(),
            ki: base.ki.clone(),
        };
        let mut path = Vec::new();
        let mut p = *parent;
        while let Some(i) = p {
            path.push(i as usize);
            p = parents[i as usize].1;
        }
        for i in path.iter().rev() {
            ctx.push(&refs[*i]);
        }
        let want = reference(
            &rig.w,
            &SHAPE,
            RowPlan::WIDE,
            &xs[j * d..(j + 1) * d],
            &ctx.k,
            &ctx.v,
            &ctx.ki,
        );
        let n = (ctx.k.len() / SHAPE.head_dim as usize + 1) as u32;
        assert_eq!(
            rig.op.read_selection(&rig.gpu, j as u32, n).unwrap(),
            want.selection
        );
        tally.add(&ys[j * d..(j + 1) * d], &want.m, "tree output");
        refs.push(want);
    }
    // Accept the branch 0 -> 3 of conversation 1 and row 2 of conversation 2.
    assert!(
        rig.store.commit(&mut rig.gpu, &[3]).is_err(),
        "a chain must start at a root"
    );
    rig.store.plan_pass(&rows).unwrap();
    rig.store.commit(&mut rig.gpu, &[0, 2, 3]).unwrap();
    assert_eq!(rig.store.len(1), Some(152));
    assert_eq!(rig.store.len(2), Some(6));
    let after = rig.store.export(&rig.gpu, 1).unwrap();
    let da = SHAPE.head_dim as usize;
    assert_eq!(&after.k[150 * da..151 * da], &refs[0].k[..]);
    assert_eq!(&after.v[151 * da..], &refs[3].v[..]);
    assert_eq!(&after.ki[151 * SHAPE.idx_dim as usize..], &refs[3].ki[..]);
    println!(
        "attention, tree over two conversations: {} of {} values bit-identical, {} live dispatches",
        tally.bit_equal, tally.values, pass.stats.dispatches
    );
}

#[test]
fn pages_are_shared_copied_on_write_and_survive_export() {
    let Some((mut gpu, _kernels)) = common::gpu("store pages") else {
        return;
    };
    let shape = StoreShape {
        key_dim: 8,
        idx_dim: 4,
        page_tokens: 64,
        pages_per_buffer: 2,
        max_rows: 8,
        precision: StorePrecision::F32,
    };
    let mut store = KvStore::new(&mut gpu, shape).unwrap();
    // Appends `n` rows whose content encodes (tag, position).
    let append = |store: &mut KvStore, gpu: &mut Gpu, conv: u64, n: usize, tag: f32| {
        let mut left = n;
        while left > 0 {
            let r = left.min(8);
            let start = store.len(conv).unwrap() as usize;
            let rows: Vec<StoreRow> = (0..r)
                .map(|j| StoreRow {
                    conversation: conv,
                    parent: if j == 0 { None } else { Some(j as u32 - 1) },
                })
                .collect();
            store.plan_pass(&rows).unwrap();
            for j in 0..r {
                let p = (start + j) as f32;
                let kv: Vec<f32> = (0..16).map(|i| tag + p + i as f32 * 0.001).collect();
                let ki: Vec<f32> = (0..4).map(|i| -(tag + p) - i as f32 * 0.001).collect();
                gpu.write_f32(store.pending_kv(), j as u64 * 16, &kv)
                    .unwrap();
                gpu.write_f32(store.pending_idx(), j as u64 * 4, &ki)
                    .unwrap();
            }
            let all: Vec<u32> = (0..r as u32).collect();
            store.commit(gpu, &all).unwrap();
            left -= r;
        }
    };
    let check = |e: &StoreExport, upto: usize, tag: f32, from: usize| {
        for p in from..upto {
            assert_eq!(e.k[p * 8], tag + p as f32, "key of position {p}");
            assert_eq!(e.v[p * 8], tag + p as f32 + 0.008, "value of position {p}");
            assert_eq!(
                e.ki[p * 4],
                -(tag + p as f32),
                "indexer key of position {p}"
            );
        }
    };
    store.open(1).unwrap();
    append(&mut store, &mut gpu, 1, 150, 0.0);
    assert_eq!(store.pages(1).unwrap().len(), 3);
    store.fork(1, 2).unwrap();
    let shared: Vec<u32> = store.pages(1).unwrap().to_vec();
    assert!(shared.iter().all(|p| store.page_refs(*p) == 2));
    assert_eq!(store.pages_in_use(), 3);
    // Each side continues differently; the full pages stay shared, the
    // partly filled last page is copied once by whoever appends first.
    append(&mut store, &mut gpu, 2, 30, 10_000.0);
    append(&mut store, &mut gpu, 1, 100, 20_000.0);
    let (p1, p2) = (
        store.pages(1).unwrap().to_vec(),
        store.pages(2).unwrap().to_vec(),
    );
    assert_eq!(p1[..2], p2[..2]);
    assert_ne!(p1[2], p2[2]);
    assert_eq!(
        p1[2], shared[2],
        "the second writer keeps the page it now owns alone"
    );
    assert_eq!(store.stats.pages_copied, 1);
    assert_eq!(store.page_refs(p1[0]), 2);
    assert_eq!(store.page_refs(p1[2]), 1);
    let (e1, e2) = (
        store.export(&gpu, 1).unwrap(),
        store.export(&gpu, 2).unwrap(),
    );
    assert_eq!((e1.len, e2.len), (250, 180));
    check(&e1, 150, 0.0, 0);
    check(&e2, 150, 0.0, 0);
    check(&e1, 250, 20_000.0, 150);
    check(&e2, 180, 10_000.0, 150);
    assert_eq!(store.stats.commit_bytes, 280 * shape.bytes_per_token());
    // Truncate and continue; import into a new conversation; close frees pages.
    store.truncate(1, 100).unwrap();
    assert_eq!(store.pages(1).unwrap().len(), 2);
    append(&mut store, &mut gpu, 1, 10, 30_000.0);
    let e1 = store.export(&gpu, 1).unwrap();
    check(&e1, 100, 0.0, 0);
    check(&e1, 110, 30_000.0, 100);
    // Conversation 2 still sees the shared prefix untouched.
    check(&store.export(&gpu, 2).unwrap(), 150, 0.0, 0);
    store.open(3).unwrap();
    store.import(&mut gpu, 3, &e2).unwrap();
    assert_eq!(store.export(&gpu, 3).unwrap(), e2);
    assert!(store.import(&mut gpu, 3, &e2).is_err());
    let before = store.pages_in_use();
    store.close(3).unwrap();
    assert_eq!(store.pages_in_use(), before - 3);
    store.close(2).unwrap();
    store.close(1).unwrap();
    assert_eq!(store.pages_in_use(), 0);
    assert!(store.is_empty());
    store.free(&mut gpu);
}

#[test]
fn imported_context_and_split_submissions_change_no_bit() {
    // A context that was imported (checkpoint) instead of computed.
    let Some(mut rig) = rig("attn import", 4, 3) else {
        return;
    };
    let (da, di, d) = (
        SHAPE.head_dim as usize,
        SHAPE.idx_dim as usize,
        SHAPE.dim as usize,
    );
    let n = 700;
    let data = StoreExport {
        len: n as u64,
        k: random_vec(n * da, 0.3, 1),
        v: random_vec(n * da, 1.0, 2),
        ki: random_vec(n * di, 1.0, 3),
    };
    rig.store.open(4).unwrap();
    rig.store.import(&mut rig.gpu, 4, &data).unwrap();
    assert_eq!(rig.store.buffers(), 4);
    let mut xs = Vec::new();
    for j in 0..3 {
        xs.extend(input(j));
    }
    rig.gpu.write_f32(rig.x, 0, &xs).unwrap();
    let rows: Vec<StoreRow> = (0..3)
        .map(|j| StoreRow {
            conversation: 4,
            parent: if j == 0 { None } else { Some(j as u32 - 1) },
        })
        .collect();
    let pass = rig
        .op
        .run(
            &mut rig.gpu,
            &mut rig.kernels,
            &rig.arena,
            &mut rig.store,
            &rows,
            RunMode::Measured,
        )
        .unwrap();
    assert_eq!(pass.selecting, 3);
    assert_eq!(pass.keys_scored, 700 + 1 + 2 + 3);
    assert_eq!(pass.indexer_bytes, pass.indexer_bytes_expected);
    let ys = rig.gpu.read_f32(rig.y, 0, 3 * d).unwrap();
    let mut ctx = Ctx {
        k: data.k.clone(),
        v: data.v.clone(),
        ki: data.ki.clone(),
    };
    for j in 0..3 {
        let want = reference(
            &rig.w,
            &SHAPE,
            RowPlan::WIDE,
            &xs[j * d..(j + 1) * d],
            &ctx.k,
            &ctx.v,
            &ctx.ki,
        );
        assert_eq!(
            rig.op
                .read_selection(&rig.gpu, j as u32, (n + j + 1) as u32)
                .unwrap(),
            want.selection
        );
        assert!(
            ys[j * d..(j + 1) * d]
                .iter()
                .zip(&want.m)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        ctx.push(&want);
    }

    // A device assumed to be slow: the same program in several submissions.
    let slow = CostModel {
        weight_bytes_per_s: 1.05e6,
        seconds_per_dispatch: 0.0,
    };
    let Some(mut a) = rig_with("attn slow", 8, 8, &slow) else {
        return;
    };
    let Some(mut b) = rig_with("attn fast", 8, 8, &CostModel::default()) else {
        return;
    };
    assert!(
        a.op.submissions() > b.op.submissions(),
        "{} submissions",
        a.op.submissions()
    );
    a.store.open(1).unwrap();
    b.store.open(1).unwrap();
    let (oa, _) = run_chain(&mut a, 1, 170, &[8, 5]);
    let (ob, _) = run_chain(&mut b, 1, 170, &[8, 5]);
    assert!(oa.iter().zip(&ob).all(|(x, y)| x.to_bits() == y.to_bits()));
    println!(
        "attention: {} submissions on a slow device, {} by default, same bits",
        a.op.submissions(),
        b.op.submissions()
    );
}
