//! The sieve in front of the exact indexer scores ([`moe_vk::attn::sieve`]): with it a pass has the
//! positions, the bits and the pages of the same pass without it.

mod common;

use moe_vk::attn::{AttnOp, AttnPass, AttnShape, AttnSpec, AttnWeights};
use moe_vk::device::Cmd;
use moe_vk::kvstore::{KvStore, StoreExport, StorePrecision, StoreRow, StoreShape};
use moe_vk::pack::{PackedMatrix, ScaleData};
use moe_vk::synth::{random_matrix, random_vec};
use moe_vk::{
    Arena, ArenaPlan, BufferId, CostModel, Gpu, Kernels, RowPlan, RunMode, UploadMode, WeightFormat,
};

const SHAPE: AttnShape = AttnShape {
    dim: 64,
    heads: 2,
    head_dim: 256,
    idx_heads: 4,
    idx_dim: 128,
    topk: 256,
    idx_eps: 1e-6,
};
const FROM: u32 = 1500;

/// One store and its operation.
struct Side {
    store: KvStore,
    op: AttnOp,
    spec: AttnSpec,
}

struct Rig {
    gpu: Gpu,
    kernels: Kernels,
    arena: Arena,
    x: BufferId,
    y: BufferId,
    /// Without and with the sieve.
    sides: [Side; 2],
    /// The sieve may pause after a pass in which it read much. These conversations are so short that
    /// it often would, and then a test would compare nothing.
    may_pause: bool,
}

/// Random rows of a matrix, `times` times one after the other.
fn repeated(format: WeightFormat, rows: u32, times: u32, seed: u64) -> (Vec<u16>, Vec<u8>) {
    let n = (rows * SHAPE.dim) as usize;
    let numbers = random_vec(n, 0.05, seed);
    let codes: Vec<u16> = (numbers.iter())
        .map(|x| match format {
            // Every code but the two that are no number.
            WeightFormat::FP8 => (x.to_bits() >> 9) as u16 % 126 + if *x < 0.0 { 128 } else { 0 },
            _ => (x.to_bits() >> 16) as u16,
        })
        .collect();
    let scales = vec![115; (rows * SHAPE.dim / 32) as usize];
    (codes.repeat(times as usize), scales.repeat(times as usize))
}

fn rig(test: &str, stage: u32, pages_per_buffer: u32) -> Option<Rig> {
    rig_of(test, stage, pages_per_buffer, false)
}

/// With `alike` the four heads of the indexer ask the same and count the same.
fn rig_of(test: &str, stage: u32, pages_per_buffer: u32, alike: bool) -> Option<Rig> {
    let (mut gpu, mut kernels) = common::gpu(test)?;
    let s = SHAPE;
    let mut norms = Vec::new();
    for (i, n) in [s.dim, s.dim, s.idx_dim, s.idx_dim].into_iter().enumerate() {
        let v = random_vec(n as usize, 0.5, 90 + i as u64);
        norms.extend(v.iter().map(|x| if i % 2 == 0 { 1.0 + x } else { *x }));
    }
    let mut w = AttnWeights {
        qkv: random_matrix(WeightFormat::FP8, (s.heads + 2) * s.head_dim, s.dim, 5),
        idx_kw: random_matrix(WeightFormat::BF16, s.idx_dim + s.idx_heads, s.dim, 6),
        idx_q: random_matrix(WeightFormat::FP8, s.idx_heads * s.idx_dim, s.dim, 7),
        wo: random_matrix(WeightFormat::FP8, s.dim, s.heads * s.head_dim, 8),
        norms,
    };
    if alike {
        let (codes, scales) = repeated(WeightFormat::FP8, s.idx_dim, s.idx_heads, 7);
        let (rows, scales) = (s.idx_heads * s.idx_dim, ScaleData::E8m0(scales));
        w.idx_q = PackedMatrix::pack(WeightFormat::FP8, rows, s.dim, &codes, &scales).unwrap();
        let (mut codes, _) = repeated(WeightFormat::BF16, s.idx_dim, 1, 6);
        codes.extend(repeated(WeightFormat::BF16, 1, s.idx_heads, 9).0);
        let rows = s.idx_dim + s.idx_heads;
        let none = ScaleData::None;
        w.idx_kw = PackedMatrix::pack(WeightFormat::BF16, rows, s.dim, &codes, &none).unwrap();
    }
    let mut plan = ArenaPlan::for_device(gpu.caps()).unwrap();
    let at = w.place(&mut plan, "attn").unwrap();
    let mut arena = Arena::create(&mut gpu, plan).unwrap();
    w.upload(&mut gpu, &mut kernels, &mut arena, &at, UploadMode::Direct)
        .unwrap();
    let x = gpu.create_buffer(8 * u64::from(s.dim) * 4).unwrap();
    let y = gpu.create_buffer(8 * u64::from(s.dim) * 4).unwrap();
    let sides = [false, true].map(|sieve| {
        let shape = StoreShape {
            key_dim: s.head_dim,
            idx_dim: s.idx_dim,
            page_tokens: 256,
            pages_per_buffer,
            max_rows: 8,
            precision: StorePrecision::F32,
        };
        let mut store = KvStore::new(&mut gpu, shape).unwrap();
        if sieve {
            store.keep_coarse(&mut gpu, FROM).unwrap();
        }
        let spec = AttnSpec {
            shape: s,
            weights: at,
            norms: w.norms.clone(),
            stage,
            max_context: 5120,
            plan: RowPlan::WIDE,
            strict: true,
            x,
            x_base: 0,
            y,
            y_base: 0,
        };
        let cost = CostModel::default();
        let op = AttnOp::new(&mut gpu, &mut kernels, &arena, &store, spec.clone(), &cost).unwrap();
        Side { store, op, spec }
    });
    Some(Rig {
        gpu,
        kernels,
        arena,
        x,
        y,
        sides,
        may_pause: false,
    })
}

/// Keys around a few centres, like those of a text; every seventh one the same.
fn conversation(n: usize, seed: u64) -> StoreExport {
    let centres = random_vec(9 * 128, 1.0, seed);
    let noise = random_vec(n * 128, 0.25, seed + 1);
    let ki = (0..n * 128)
        .map(|i| {
            let row = i / 128;
            let c = centres[(row * 5 % 9) * 128 + i % 128];
            if row % 7 == 3 { c } else { c + noise[i] }
        })
        .collect();
    StoreExport {
        len: n as u64,
        k: random_vec(n * 256, 0.02, seed + 2),
        v: random_vec(n * 256, 0.03, seed + 3),
        ki,
    }
}

impl Rig {
    /// Runs the same pass on both sides, compares everything it gives and commits `keep` rows.
    /// Returns what the side with the sieve did.
    fn pass(&mut self, rows: &[StoreRow], seed: u64, keep: &[u32]) -> AttnPass {
        let d = SHAPE.dim as usize;
        self.gpu
            .write_f32(self.x, 0, &random_vec(8 * d, 1.0, seed))
            .unwrap();
        let mut seen = Vec::new();
        let mut last = None;
        for side in &mut self.sides {
            let (gpu, kernels, arena) = (&mut self.gpu, &mut self.kernels, &self.arena);
            let store = &mut side.store;
            while store.has_coarse() && !self.may_pause && store.coarse_begin().is_none() {}
            let pass = side
                .op
                .run(gpu, kernels, arena, store, rows, RunMode::Measured)
                .unwrap();
            assert_eq!(pass.indexer_bytes, pass.indexer_bytes_expected);
            let layout = store.pass().clone();
            let bits = |v: Vec<f32>| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
            let positions: Vec<Vec<u32>> = (0..rows.len())
                .map(|r| {
                    side.op
                        .read_selection(gpu, r as u32, layout.rows[r].context())
                })
                .collect::<Result<_, _>>()
                .unwrap();
            let y = gpu.read_f32(self.y, 0, rows.len() * d).unwrap();
            // Every score the sieve let through is the exact one.
            let scores: Vec<Vec<f32>> = (0..rows.len())
                .map(|r| side.op.read_scores(gpu, r as u32, layout.rows[r].context()))
                .collect::<Result<_, _>>()
                .unwrap();
            store.commit(gpu, keep).unwrap();
            seen.push((positions, bits(y), scores, layout));
            last = Some(pass);
        }
        let (positions, y, scores, layout) = &seen[0];
        assert_eq!(*positions, seen[1].0);
        assert_eq!(*y, seen[1].1);
        for (r, (full, sieved)) in scores.iter().zip(&seen[1].2).enumerate() {
            if layout.rows[r].context() <= SHAPE.topk {
                continue;
            }
            let least = positions[r]
                .iter()
                .map(|p| full[*p as usize])
                .fold(f32::INFINITY, f32::min);
            for (at, (f, s)) in full.iter().zip(sieved).enumerate() {
                let same = f.to_bits() == s.to_bits();
                assert!(
                    same || (*s < -3e38 && *f < least),
                    "row {r} at {at}: {f} {s}"
                );
            }
        }
        last.unwrap()
    }

    fn both(&mut self, f: impl Fn(&mut Gpu, &mut KvStore)) {
        for side in &mut self.sides {
            f(&mut self.gpu, &mut side.store);
        }
    }

    fn free(mut self) {
        for side in self.sides {
            side.op.free(&mut self.gpu);
            side.store.free(&mut self.gpu);
        }
        self.arena.free(&mut self.gpu);
        self.gpu.destroy_buffer(self.x);
        self.gpu.destroy_buffer(self.y);
    }
}

fn chain(conversation: u64, n: u32) -> Vec<StoreRow> {
    (0..n)
        .map(|j| StoreRow {
            conversation,
            parent: j.checked_sub(1),
        })
        .collect()
}

/// Whether the pass read copies: far less than every key.
fn sieved(p: &AttnPass) -> bool {
    p.keys_scored < 1000
}

#[test]
fn every_row_stage_chooses_the_same_positions() {
    for stage in [1u32, 2, 3, 4, 8] {
        let Some(mut rig) = rig("index_sieve stages", stage, 5) else {
            return;
        };
        let data = conversation(3400 + stage as usize, u64::from(stage));
        rig.both(|gpu, store| {
            store.open(1).unwrap();
            store.import(gpu, 1, &data).unwrap();
        });
        // The first pass makes the copies, the others use them.
        assert!(!sieved(&rig.pass(&chain(1, stage), 40, &[0])));
        for (i, live) in [stage, 1, stage].into_iter().enumerate() {
            let p = rig.pass(&chain(1, live), 41 + i as u64, &[0]);
            assert!(sieved(&p), "stage {stage}: {} keys", p.keys_scored);
        }
        rig.free();
    }
}

#[test]
fn pages_that_change_and_pages_that_are_shared() {
    let Some(mut rig) = rig("index_sieve pages", 4, 8) else {
        return;
    };
    let data = conversation(2300, 20);
    let short = conversation(700, 30);
    rig.both(|gpu, store| {
        store.open(1).unwrap();
        store.import(gpu, 1, &data).unwrap();
        store.open(3).unwrap();
        store.import(gpu, 3, &short).unwrap();
    });
    rig.pass(&chain(1, 2), 50, &[0, 1]);
    assert!(sieved(&rig.pass(&chain(1, 2), 51, &[])));
    // Two conversations over the same pages, and one that is too short for the sieve, in a pass.
    rig.both(|_, store| store.fork(1, 2).unwrap());
    let mut rows = chain(1, 2);
    rows.extend(chain(2, 1));
    rows.extend(chain(3, 1));
    rig.pass(&rows, 52, &[0, 2, 3]);
    // Back into the middle of a page that has a copy, and other tokens behind it: once while the
    // page is shared, once when it is not.
    rig.both(|_, store| store.truncate(2, 1900).unwrap());
    for i in 0..60 {
        let p = rig.pass(&chain(2, 3), 60 + i, &[0, 1, 2]);
        assert!(sieved(&p), "pass {i}: {} keys", p.keys_scored);
    }
    rig.both(|_, store| {
        store.close(2).unwrap();
        store.truncate(1, 2050).unwrap();
    });
    for i in 0..70 {
        let p = rig.pass(&chain(1, 4), 200 + i, &[0, 1, 2, 3]);
        assert!(sieved(&p), "pass {i}: {} keys", p.keys_scored);
    }
    assert!(sieved(&rig.pass(&chain(1, 4), 300, &[])));
    // The pages go to another conversation.
    let other = conversation(2600, 70);
    rig.both(|gpu, store| {
        store.close(1).unwrap();
        store.open(4).unwrap();
        store.import(gpu, 4, &other).unwrap();
    });
    assert!(!sieved(&rig.pass(&chain(4, 1), 301, &[0])));
    assert!(sieved(&rig.pass(&chain(4, 1), 302, &[0])));
    rig.free();
}

/// Pages move down when memory is given back ([`KvStore::plan_moves`]), also onto pages that had
/// copies of their own.
#[test]
fn pages_that_move() {
    let Some(mut rig) = rig("index_sieve moves", 2, 40) else {
        return;
    };
    let (first, second) = (conversation(2900, 100), conversation(2600, 110));
    rig.both(|gpu, store| {
        store.open(1).unwrap();
        store.import(gpu, 1, &first).unwrap();
        store.open(2).unwrap();
        store.import(gpu, 2, &second).unwrap();
    });
    for (c, seed) in [(1, 400), (2, 410)] {
        assert!(!sieved(&rig.pass(&chain(c, 2), seed, &[0])));
        assert!(sieved(&rig.pass(&chain(c, 2), seed + 1, &[0])));
    }
    rig.both(|gpu, store| {
        let before = store.pages(2).unwrap().to_vec();
        store.close(1).unwrap();
        let from = *before.iter().min().unwrap();
        let moves = store.plan_moves(from, 40 - from).unwrap();
        assert_eq!(moves.len(), before.len());
        // Every part of a page, its coarse copy among them, as the backend copies them.
        let mut cmds = Vec::new();
        for (old, new) in moves {
            let (old, new) = (store.page_parts(old, 1), store.page_parts(new, 1));
            for (a, b) in old.into_iter().zip(new) {
                cmds.push(Cmd::Copy {
                    src: a.buffer,
                    src_offset: a.offset,
                    dst: b.buffer,
                    dst_offset: b.offset,
                    bytes: a.bytes,
                });
            }
        }
        gpu.run_once(&[cmds]).unwrap();
        assert!(store.pages(2).unwrap().iter().all(|p| *p < from));
    });
    // None of the old copies counts; new ones are made.
    assert!(!sieved(&rig.pass(&chain(2, 2), 420, &[0, 1])));
    for i in 0..3 {
        assert!(sieved(&rig.pass(&chain(2, 2), 421 + i, &[0, 1])));
    }
    rig.free();
}

/// A conversation leaves for the disk and comes back into pages that held another one: rows are
/// appended, then their records written ([`KvStore::page_runs`]).
#[test]
fn a_conversation_comes_back_from_disk() {
    let Some(mut rig) = rig("index_sieve disk", 2, 24) else {
        return;
    };
    let (data, other) = (conversation(2700, 120), conversation(2700, 130));
    rig.both(|gpu, store| {
        store.open(1).unwrap();
        store.import(gpu, 1, &data).unwrap();
    });
    rig.pass(&chain(1, 2), 500, &[0, 1]);
    assert!(sieved(&rig.pass(&chain(1, 2), 501, &[0])));
    rig.both(|gpu, store| {
        let kept = store.export(gpu, 1).unwrap();
        store.close(1).unwrap();
        // The pages serve another conversation meanwhile.
        store.open(2).unwrap();
        store.import(gpu, 2, &other).unwrap();
        store.close(2).unwrap();
        store.open(1).unwrap();
        // In two pieces, the first of which ends inside a page.
        for (from, to) in [(0, 1000), (1000, kept.len)] {
            store.append_rows(gpu, 1, to - from).unwrap();
            for run in store.page_runs(1, from, to).unwrap() {
                let rows = run.first as usize..(run.first + run.count) as usize;
                let keys = &kept.ki[rows.start * 128..rows.end * 128];
                gpu.write_f32(run.idx.0, run.idx.1, keys).unwrap();
                let width = 256;
                let mut kv = Vec::new();
                for row in rows {
                    kv.extend_from_slice(&kept.k[row * width..][..width]);
                    kv.extend_from_slice(&kept.v[row * width..][..width]);
                }
                gpu.write_f32(run.kv.0, run.kv.1, &kv).unwrap();
            }
        }
        let back = store.export(gpu, 1).unwrap();
        assert!(back.ki == kept.ki && back.k == kept.k && back.v == kept.v);
    });
    assert!(!sieved(&rig.pass(&chain(1, 2), 502, &[0, 1])));
    for i in 0..3 {
        assert!(sieved(&rig.pass(&chain(1, 2), 503 + i, &[0, 1])));
    }
    rig.free();
}

/// Keys written into a page that is not touched: the pass fails instead of using the old copy.
#[test]
fn a_write_that_does_not_touch_its_page_is_noticed() {
    let Some(mut rig) = rig("index_sieve touch", 1, 20) else {
        return;
    };
    let data = conversation(2600, 140);
    rig.both(|gpu, store| {
        store.open(1).unwrap();
        store.import(gpu, 1, &data).unwrap();
    });
    rig.pass(&chain(1, 1), 600, &[]);
    assert!(sieved(&rig.pass(&chain(1, 1), 601, &[])));
    let Rig {
        gpu,
        kernels,
        arena,
        sides,
        ..
    } = &mut rig;
    let Side { store, op, .. } = &mut sides[1];
    let run = store.page_runs(1, 300, 301).unwrap()[0];
    gpu.write_f32(run.idx.0, run.idx.1, &[0.5; 128]).unwrap();
    let rows = chain(1, 1);
    let e = op.run(gpu, kernels, arena, store, &rows, RunMode::Measured);
    let e = e.unwrap_err().to_string();
    assert!(e.contains("without `touch`"), "{e}");
    rig.free();
}

#[test]
fn a_conversation_without_differences_pauses_the_sieve() {
    let Some(mut rig) = rig("index_sieve pause", 1, 20) else {
        return;
    };
    rig.may_pause = true;
    // All keys the same: every position could be among the best.
    let mut data = conversation(2600, 80);
    let one = data.ki[..128].to_vec();
    data.ki
        .chunks_mut(128)
        .for_each(|k| k.copy_from_slice(&one));
    rig.both(|gpu, store| {
        store.open(1).unwrap();
        store.import(gpu, 1, &data).unwrap();
    });
    rig.pass(&chain(1, 1), 81, &[]);
    let p = rig.pass(&chain(1, 1), 82, &[]);
    assert!(sieved(&p) && p.indexer_bytes > 2600 * 512);
    for i in 0..3 {
        let p = rig.pass(&chain(1, 1), 83 + i, &[]);
        assert_eq!(p.keys_scored, 2601);
    }
    rig.free();
}

/// The sharpest case of the bound: what rounding took from a key lies exactly in the direction of
/// the query, so that its coarse score is too low by nearly all the bound allows. By its exact
/// score it is the last of the best; the keys behind it have copies without any error. A bound a
/// fifth too small loses it.
#[test]
fn a_key_that_needs_the_whole_bound_is_kept() {
    const AT: usize = 777;
    let Some(mut rig) = rig_of("index_sieve bound", 1, 20, true) else {
        return;
    };
    let mut data = conversation(2600, 150);
    let first = data.clone();
    rig.both(|gpu, store| {
        store.open(1).unwrap();
        store.import(gpu, 1, &first).unwrap();
        store.open(2).unwrap();
    });
    // The queries depend on the input alone. The heads have to count upwards.
    let (seed, queries, weights) = (700..740)
        .find_map(|seed| {
            rig.pass(&chain(1, 1), seed, &[]);
            let (q, w) = rig.sides[0].op.read_queries(&rig.gpu, 0).unwrap();
            (w[0] > 0.0).then_some((seed, q, w))
        })
        .unwrap();
    let q = &queries[..128];
    for h in 1..4 {
        assert!(queries[h * 128..][..128] == *q && weights[h] == weights[0]);
    }
    // One large number, which is a code without error, and small ones that all become zero.
    let (peak, top) = (q.iter().copied().enumerate())
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let others = |f: fn(f32, f32) -> f32| {
        (q.iter().enumerate())
            .filter(|(j, _)| *j != peak)
            .fold(0.0, |a, (_, x)| f(a, *x))
    };
    let largest = others(|a, x| a.max(x.abs()));
    let square = others(|a, x| a + x * x);
    let step = 0.48 / 127.0 / largest;
    let key = |peak_value: f32, rest: f32| -> Vec<f32> {
        let mut k: Vec<f32> = q.iter().map(|x| x * rest).collect();
        k[peak] = peak_value;
        k
    };
    // Its score is `top + gain`, by its copy `top`; those behind it have a little less.
    let gain = step * square;
    let behind = 1.0 + 0.97 * gain / top;
    for (row, k) in data.ki.chunks_mut(128).enumerate() {
        k.copy_from_slice(&match row {
            AT => key(1.0, step),
            _ if row % 10 == 3 && row / 10 < 255 => key(1.3, 0.0),
            _ if row % 4 == 0 => key(behind, 0.0),
            _ => key(-1.0, 0.0),
        });
    }
    rig.both(|gpu, store| store.import(gpu, 2, &data).unwrap());
    assert!(!sieved(&rig.pass(&chain(2, 1), seed, &[])));
    assert!(sieved(&rig.pass(&chain(2, 1), seed, &[])));
    let chosen = rig.sides[1].op.read_selection(&rig.gpu, 0, 2601).unwrap();
    assert!(chosen.contains(&(AT as u32)));
    let better = chosen.iter().filter(|p| **p % 10 == 3).count();
    assert_eq!(better, 255, "the key is not the last of the best");
    rig.free();
}

/// The switch goes off and on while the conversation is there, as `moe tune --long` does it. What
/// was written without the sieve, also into pages that had copies, is not read from old ones.
#[test]
fn switched_off_and_on_with_a_conversation() {
    let Some(mut rig) = rig("index_sieve switched", 2, 20) else {
        return;
    };
    let data = conversation(2700, 160);
    rig.both(|gpu, store| {
        store.open(1).unwrap();
        store.import(gpu, 1, &data).unwrap();
    });
    rig.pass(&chain(1, 2), 800, &[0, 1]);
    assert!(sieved(&rig.pass(&chain(1, 2), 801, &[0, 1])));
    for (on, seed) in [(false, 810), (true, 820), (false, 830), (true, 840)] {
        let Rig {
            gpu,
            kernels,
            arena,
            sides,
            ..
        } = &mut rig;
        let side = &mut sides[1];
        assert!(side.store.use_coarse(on));
        let cost = CostModel::default();
        let spec = side.spec.clone();
        let op = AttnOp::new(gpu, kernels, arena, &side.store, spec, &cost).unwrap();
        std::mem::replace(&mut side.op, op).free(gpu);
        if !on {
            // Back into the middle of a page with a copy, and on from there.
            rig.both(|_, store| store.truncate(1, 1900).unwrap());
        }
        for i in 0..90 {
            let p = rig.pass(&chain(1, 2), seed * 100 + i, &[0, 1]);
            if on && i > 0 {
                assert!(sieved(&p), "pass {i}: {} keys", p.keys_scored);
            }
            assert!(on || !sieved(&p));
        }
    }
    rig.free();
}
