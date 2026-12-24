//! Self test and short measurement of the attention sublayer, its store and
//! the output head (used by the `vk_selftest` example).

use crate::arena::{Arena, ArenaPlan, UploadMode};
use crate::attn::{AttnOp, AttnShape, AttnSpec, AttnWeights, MatRef, RMAX, reference};
use crate::device::{Gpu, RunMode};
use crate::error::{Error, Result};
use crate::head::{Head, HeadMethod, HeadRef, HeadSpec, Presort, SampleSpec, probe};
use crate::indexer::indexer_bytes;
use crate::kernelgen::{RowPlan, WeightFormat};
use crate::kernels::{CostModel, Kernels};
use crate::kvstore::{KvStore, StoreExport, StorePrecision, StoreRow, StoreShape};
use crate::mathfn_attn::NoiseKeys;
use crate::selftest::Check;
use crate::synth::{Rng, random_matrix, random_vec};
use serde_json::{Value, json};

/// Synthetic weights of an attention layer.
pub fn synthetic_attention(shape: &AttnShape, seed: u64) -> AttnWeights {
    let s = shape;
    let mut norms = Vec::new();
    for (i, n) in [s.dim, s.dim, s.idx_dim, s.idx_dim].into_iter().enumerate() {
        let v = random_vec(n as usize, 0.5, seed + 10 + i as u64);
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

fn chain(n: usize) -> Vec<StoreRow> {
    (0..n)
        .map(|j| StoreRow {
            conversation: 1,
            parent: if j == 0 { None } else { Some(j as u32 - 1) },
        })
        .collect()
}

fn check(name: &str, r: Result<(usize, usize, f64, String)>) -> Check {
    match r {
        Ok((values, equal, worst, note)) => Check {
            name: name.to_string(),
            ok: worst <= 1.0,
            values,
            bit_equal_cpu: equal,
            worst,
            note,
        },
        Err(e) => Check {
            name: name.to_string(),
            ok: false,
            values: 0,
            bit_equal_cpu: 0,
            worst: f64::INFINITY,
            note: e.to_string(),
        },
    }
}

/// Compares in units of the tolerance `1e-4 * rms(want)`.
fn tally(got: &[f32], want: &[f32], acc: &mut (usize, usize, f64)) {
    let rms = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / want.len().max(1) as f64)
        .sqrt()
        .max(1e-30);
    if got.len() != want.len() {
        acc.2 = f64::INFINITY;
        return;
    }
    for (g, w) in got.iter().zip(want) {
        acc.0 += 1;
        acc.1 += usize::from(g.to_bits() == w.to_bits());
        let d = (f64::from(*g) - f64::from(*w)).abs() / (1e-4 * rms);
        acc.2 = if d.is_nan() {
            f64::INFINITY
        } else {
            acc.2.max(d)
        };
    }
}

fn attention_check(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    shape: AttnShape,
    tokens: usize,
) -> Result<(usize, usize, f64, String)> {
    let w = synthetic_attention(&shape, 21);
    let mut plan = ArenaPlan::for_device(gpu.caps())?;
    let at = w.place(&mut plan, "attn")?;
    let mut arena = Arena::create(gpu, plan)?;
    w.upload(gpu, kernels, &mut arena, &at, UploadMode::Direct)?;
    let mut store = KvStore::new(
        gpu,
        StoreShape {
            key_dim: shape.head_dim,
            idx_dim: shape.idx_dim,
            page_tokens: 64,
            pages_per_buffer: 2,
            max_rows: RMAX,
            precision: StorePrecision::F32,
        },
    )?;
    let d = shape.dim as usize;
    let x = gpu.create_buffer(8 * d as u64 * 4)?;
    let y = gpu.create_buffer(8 * d as u64 * 4)?;
    let mut op = AttnOp::new(
        gpu,
        kernels,
        &arena,
        &store,
        AttnSpec {
            shape,
            weights: at,
            norms: w.norms.clone(),
            stage: 8,
            max_context: 1024,
            plan: RowPlan::WIDE,
            strict: true,
            x,
            x_base: 0,
            y,
            y_base: 0,
        },
        &CostModel::default(),
    )?;
    store.open(1)?;
    let mut acc = (0usize, 0usize, 0f64);
    let (mut ck, mut cv, mut cki) = (Vec::new(), Vec::new(), Vec::new());
    let (mut selecting, mut wrong, mut balance) = (0u32, 0usize, true);
    let mut t = 0;
    while t < tokens {
        let n = [8usize, 3, 1, 5][(t / 3) % 4].min(tokens - t);
        let mut xs = Vec::new();
        for j in 0..n {
            // Repeated inputs give groups of identical indexer keys (ties).
            xs.extend(random_vec(d, 1.0, 900 + ((t + j) % 23) as u64));
        }
        gpu.write_f32(x, 0, &xs)?;
        let pass = op.run(
            gpu,
            kernels,
            &arena,
            &mut store,
            &chain(n),
            RunMode::Batched,
        )?;
        selecting += pass.selecting;
        balance &= pass.indexer_bytes == pass.indexer_bytes_expected;
        let ys = gpu.read_f32(y, 0, n * d)?;
        for j in 0..n {
            let want = reference(
                &w,
                &shape,
                RowPlan::WIDE,
                &xs[j * d..(j + 1) * d],
                &ck,
                &cv,
                &cki,
            );
            let sel = op.read_selection(gpu, j as u32, (t + j + 1) as u32)?;
            wrong += usize::from(sel != want.selection);
            tally(&ys[j * d..(j + 1) * d], &want.m, &mut acc);
            let (k, v, ki) = store.read_pending(gpu, j as u32)?;
            tally(&k, &want.k, &mut acc);
            tally(&v, &want.v, &mut acc);
            tally(&ki, &want.ki, &mut acc);
            ck.extend(want.k);
            cv.extend(want.v);
            cki.extend(want.ki);
        }
        let all: Vec<u32> = (0..n as u32).collect();
        store.commit(gpu, &all)?;
        t += n;
    }
    let exp = store.export(gpu, 1)?;
    tally(&exp.k, &ck, &mut acc);
    tally(&exp.ki, &cki, &mut acc);
    if wrong > 0 || !balance {
        acc.2 = f64::INFINITY;
    }
    let note = format!(
        "{tokens} positions, {selecting} with selection, {wrong} selections differ, byte balance {}",
        if balance { "ok" } else { "off" }
    );
    op.free(gpu);
    store.free(gpu);
    arena.free(gpu);
    gpu.destroy_buffer(x);
    gpu.destroy_buffer(y);
    Ok((acc.0, acc.1, acc.2, note))
}

fn noise_check(gpu: &mut Gpu, kernels: &mut Kernels) -> Result<(usize, usize, f64, String)> {
    let mut rng = Rng(5);
    let mut records = Vec::new();
    let mut want = Vec::new();
    for i in 0..2048u64 {
        let keys = NoiseKeys::new(rng.next_u64(), i * 31);
        let token = (rng.next_u64() % 262_144) as u32;
        records.extend([
            0,
            token,
            keys.coarse as u32,
            (keys.coarse >> 32) as u32,
            keys.fine as u32,
            (keys.fine >> 32) as u32,
            0,
            0,
        ]);
        want.push((keys.bits(token), keys.gumbel(token).to_bits()));
    }
    let out = probe(gpu, kernels, &records)?;
    let mut equal = 0;
    for (i, (bits, g)) in want.iter().enumerate() {
        let o = &out[i * 8..];
        let got = (
            u64::from(o[0]) | (u64::from(o[1]) << 32),
            u64::from(o[2]) | (u64::from(o[3]) << 32),
        );
        equal += usize::from(got == (*bits, *g));
    }
    let worst = if equal == want.len() {
        0.0
    } else {
        f64::INFINITY
    };
    Ok((
        want.len(),
        equal,
        worst,
        "noise bits and Gumbel variate in emulated binary64".into(),
    ))
}

struct HeadRig {
    arena: Arena,
    head: Head,
    twin: Option<HeadRef>,
    x: crate::device::BufferId,
    vocab: u32,
    dim: u32,
    exact_row_bytes: u64,
}

fn head_rig(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    vocab: u32,
    dim: u32,
    bits: u8,
    twin: bool,
    cost: &CostModel,
) -> Result<HeadRig> {
    let exact = random_matrix(WeightFormat::BF16, vocab, dim, 3);
    let pre = Presort::build(&exact, bits)?;
    let mut plan = ArenaPlan::for_device(gpu.caps())?;
    let e = MatRef::place(&mut plan, "head", &exact)?;
    let l = MatRef::place(&mut plan, "head.low", &pre.lowres)?;
    let mut arena = Arena::create(gpu, plan)?;
    arena.upload(
        gpu,
        kernels,
        e.placement,
        &exact.bytes(),
        UploadMode::GpuCopy,
    )?;
    arena.upload(
        gpu,
        kernels,
        l.placement,
        &pre.lowres.bytes(),
        UploadMode::GpuCopy,
    )?;
    let x = gpu.create_buffer(8 * u64::from(dim) * 4)?;
    let head = Head::new(
        gpu,
        kernels,
        &arena,
        HeadSpec {
            exact: e,
            lowres: Some(l),
            eps: pre.eps.clone(),
            stage: 4,
            cap: 2048,
            strict: true,
            x,
            x_base: 0,
            screen: None,
            rank: false,
        },
        cost,
    )?;
    Ok(HeadRig {
        arena,
        head,
        twin: if twin {
            Some(HeadRef::new(&exact)?)
        } else {
            None
        },
        x,
        vocab,
        dim,
        exact_row_bytes: exact.row_bytes(),
    })
}

impl HeadRig {
    fn free(self, gpu: &mut Gpu) {
        self.head.free(gpu);
        self.arena.free(gpu);
        gpu.destroy_buffer(self.x);
    }
}

fn head_check(gpu: &mut Gpu, kernels: &mut Kernels) -> Result<(usize, usize, f64, String)> {
    let mut rig = head_rig(gpu, kernels, 8192 + 320, 96, 8, true, &CostModel::default())?;
    let d = rig.dim as usize;
    let mut acc = (0usize, 0usize, 0f64);
    let mut agree = true;
    let mut candidates = (0u64, 0u64);
    for round in 0..6u64 {
        let mut xs = Vec::new();
        for j in 0..4 {
            xs.extend(random_vec(d, 1.0 + round as f32, 50 + round * 4 + j));
        }
        gpu.write_f32(rig.x, 0, &xs)?;
        let specs: Vec<SampleSpec> = (0..4u64)
            .map(|j| SampleSpec {
                temperature: [0.0, 1.0, 0.7, 1.0][j as usize],
                top_k: [0, 0, 20, 0][j as usize],
                top_p: 1.0,
                min_p: [0.0, 0.0, 0.0, 0.005][j as usize],
                seed: round,
                position: round * 4 + j,
            })
            .collect();
        let (full, _) = rig
            .head
            .sample(gpu, HeadMethod::Full, &specs, &[], RunMode::Batched)?;
        for j in 0..4usize {
            let got = rig.head.read_logits(gpu, j as u32)?;
            let want = rig
                .twin
                .as_ref()
                .map(|t| t.logits(&xs[j * d..(j + 1) * d]))
                .unwrap_or_default();
            tally(&got, &want, &mut acc);
            if j == 0 {
                // Greedy: the lowest token with the largest logit.
                let best = want.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let arg = want.iter().position(|v| *v == best).map(|p| p as u32);
                agree &= full[0].token == arg;
            }
        }
        let (pre, _) =
            rig.head
                .sample(gpu, HeadMethod::Presorted, &specs, &[], RunMode::Batched)?;
        for (a, b) in full.iter().zip(&pre) {
            agree &=
                a.token.is_some() && a.token == b.token && a.score.to_bits() == b.score.to_bits();
            candidates.0 += u64::from(a.candidates);
            candidates.1 += u64::from(b.candidates);
        }
    }
    if !agree {
        acc.2 = f64::INFINITY;
    }
    let note = format!(
        "logits against the host twin; drawn token and score of the presorted head {} the full head; mean candidates {:.1} (full) and {:.1} (presorted, 8 bit)",
        if agree { "equal" } else { "DIFFER from" },
        candidates.0 as f64 / 24.0,
        candidates.1 as f64 / 24.0
    );
    rig.free(gpu);
    Ok((acc.0, acc.1, acc.2, note))
}

/// Checks of the attention sublayer, the store and the head against their
/// host twins. `full` adds the attention in the shape of Mistral 5 Nano.
pub fn self_test(gpu: &mut Gpu, kernels: &mut Kernels, full: bool) -> Vec<Check> {
    let small = AttnShape {
        dim: 64,
        heads: 2,
        head_dim: 256,
        idx_heads: 4,
        idx_dim: 32,
        topk: 128,
        idx_eps: 1e-6,
    };
    let mut out = vec![
        check("noise/binary64", noise_check(gpu, kernels)),
        check(
            "attention/small/bundles-1-8",
            attention_check(gpu, kernels, small, 200),
        ),
        check("head/full+presorted", head_check(gpu, kernels)),
    ];
    if full {
        out.push(check(
            "attention/nano-shape",
            attention_check(gpu, kernels, AttnShape::NANO, 12),
        ));
    }
    out
}

fn synthetic_rows(n: usize, width: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    (0..n * width).map(|_| rng.unit()).collect()
}

/// Indexer at long contexts with the indexer shape of Mistral 5 Nano
/// (4 heads of 128, best 2048, keys in `f32`): bytes of keys read per token
/// and layer, dispatches, submissions and time, for one row and for eight
/// rows in a chain. The other widths are small; they do not enter the
/// indexer.
pub fn measure_indexer(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    cost: &CostModel,
    contexts: &[u32],
    rounds: u32,
) -> Result<Vec<Value>> {
    let shape = AttnShape {
        dim: 64,
        heads: 2,
        head_dim: 256,
        idx_heads: 4,
        idx_dim: 128,
        topk: 2048,
        idx_eps: 1e-6,
    };
    let w = synthetic_attention(&shape, 33);
    let mut plan = ArenaPlan::for_device(gpu.caps())?;
    let at = w.place(&mut plan, "attn")?;
    let mut arena = Arena::create(gpu, plan)?;
    w.upload(gpu, kernels, &mut arena, &at, UploadMode::Direct)?;
    let d = shape.dim as usize;
    let x = gpu.create_buffer(8 * d as u64 * 4)?;
    let y = gpu.create_buffer(8 * d as u64 * 4)?;
    gpu.write_f32(x, 0, &random_vec(8 * d, 1.0, 4))?;
    let mut rows_out = Vec::new();
    for &context in contexts {
        let max_context = context.next_multiple_of(256) + 256;
        let mut store = KvStore::new(
            gpu,
            StoreShape {
                key_dim: shape.head_dim,
                idx_dim: shape.idx_dim,
                page_tokens: 256,
                pages_per_buffer: max_context / 256,
                max_rows: RMAX,
                precision: StorePrecision::F32,
            },
        )?;
        store.open(1)?;
        let n = context as usize - 1;
        store.import(
            gpu,
            1,
            &StoreExport {
                len: n as u64,
                k: synthetic_rows(n, 256, 1),
                v: synthetic_rows(n, 256, 2),
                ki: synthetic_rows(n, 128, 3),
            },
        )?;
        let mut op = AttnOp::new(
            gpu,
            kernels,
            &arena,
            &store,
            AttnSpec {
                shape,
                weights: at,
                norms: w.norms.clone(),
                stage: 8,
                max_context,
                plan: RowPlan::WIDE,
                strict: true,
                x,
                x_base: 0,
                y,
                y_base: 0,
            },
            cost,
        )?;
        for live in [1usize, 8] {
            let mut seconds = Vec::new();
            let mut last = None;
            for _ in 0..rounds.max(1) {
                let pass = op.run(
                    gpu,
                    kernels,
                    &arena,
                    &mut store,
                    &chain(live),
                    RunMode::Measured,
                )?;
                seconds.push(pass.stats.total_s);
                last = Some(pass);
            }
            seconds.sort_by(|a, b| a.total_cmp(b));
            let pass = last.ok_or_else(|| Error::Plan("no pass".into()))?;
            rows_out.push(json!({
                "kernel": "attention sublayer with indexer",
                "context": context,
                "rows": live,
                "indexer_bytes_per_pass": pass.indexer_bytes,
                "indexer_bytes_expected": pass.indexer_bytes_expected,
                "indexer_bytes_per_token_and_layer_single_row": indexer_bytes(u64::from(context), u64::from(shape.topk), u64::from(shape.idx_dim)),
                "keys_scored": pass.keys_scored,
                "gather_bytes": pass.gather_bytes,
                "selecting_rows": pass.selecting,
                "live_dispatches": pass.stats.dispatches,
                "submissions": pass.stats.submissions,
                "seconds_median": seconds[seconds.len() / 2],
                "longest_submission_s": pass.stats.longest_s,
                "indexer_gb_per_s": pass.indexer_bytes as f64 / seconds[seconds.len() / 2] / 1e9,
            }));
        }
        op.free(gpu);
        store.free(gpu);
    }
    arena.free(gpu);
    gpu.destroy_buffer(x);
    gpu.destroy_buffer(y);
    Ok(rows_out)
}

/// The head at the real vocabulary size and a given width: time, bytes and
/// candidates per method (synthetic weights, so the candidate numbers say
/// nothing about a trained model).
pub fn measure_head(
    gpu: &mut Gpu,
    kernels: &mut Kernels,
    cost: &CostModel,
    dim: u32,
    bits: u8,
    rounds: u32,
) -> Result<Vec<Value>> {
    let mut rig = head_rig(gpu, kernels, 262_144, dim, bits, false, cost)?;
    let d = dim as usize;
    gpu.write_f32(rig.x, 0, &random_vec(4 * d, 1.0, 8))?;
    let full_bytes = u64::from(rig.vocab) * rig.exact_row_bytes;
    let list: Vec<u32> = (0..2048u32).map(|i| i * 127).collect();
    let mut out = Vec::new();
    let settings: [(&str, SampleSpec); 3] = [
        ("greedy", SampleSpec::greedy()),
        (
            "temperature 1, min_p 0.005",
            SampleSpec {
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.005,
                seed: 1,
                position: 2,
            },
        ),
        (
            "top_k 20",
            SampleSpec {
                temperature: 1.0,
                top_k: 20,
                top_p: 1.0,
                min_p: 0.0,
                seed: 1,
                position: 2,
            },
        ),
    ];
    for (method, name) in [
        (HeadMethod::Full, "full"),
        (HeadMethod::Presorted, "presorted"),
        (HeadMethod::Shortlist, "shortlist-2048 (draft)"),
    ] {
        for (setting, spec) in &settings {
            for live in [1usize, 4] {
                let specs: Vec<SampleSpec> = (0..live)
                    .map(|j| SampleSpec {
                        position: spec.position + j as u64,
                        ..*spec
                    })
                    .collect();
                let mut seconds = Vec::new();
                let mut last = None;
                for _ in 0..rounds.max(1) {
                    let (res, pass) =
                        rig.head
                            .sample(gpu, method, &specs, &list, RunMode::Measured)?;
                    seconds.push(pass.stats.total_s);
                    last = Some((res, pass));
                }
                seconds.sort_by(|a, b| a.total_cmp(b));
                let (res, pass) = last.ok_or_else(|| Error::Plan("no pass".into()))?;
                let median = seconds[seconds.len() / 2];
                out.push(json!({
                    "kernel": format!("head {name}"),
                    "setting": setting,
                    "rows": live,
                    "dim": dim,
                    "lowres_bits": bits,
                    "live_dispatches": pass.stats.dispatches,
                    "submissions": pass.stats.submissions,
                    "seconds_median": median,
                    "longest_submission_s": pass.stats.longest_s,
                    "exact_bytes": pass.exact_bytes,
                    "bound_bytes": pass.bound_bytes,
                    "bytes_share_of_full_head": (pass.exact_bytes + pass.bound_bytes) as f64 / full_bytes as f64,
                    "gb_per_s": (pass.exact_bytes + pass.bound_bytes) as f64 / median / 1e9,
                    "candidates": res.iter().map(|c| c.candidates).collect::<Vec<_>>(),
                    "fell_back": pass.fallbacks,
                    "decided_on_device": res.iter().filter(|c| c.token.is_some()).count(),
                }));
            }
        }
    }
    rig.free(gpu);
    Ok(out)
}
