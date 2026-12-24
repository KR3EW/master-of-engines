//! Output head on the tiny checkpoints: logits against the golden values
//! and the host twin, and the three ways to the token against the sampler
//! of `moe-sample` at the real vocabulary size.

mod attn_support;
mod common;

use attn_support::{Checkpoint, Golden, Model, TOLERANCE, deviation};
use moe_sample::{SamplerParams, sample};
use moe_vk::attn::MatRef;
use moe_vk::head::{Head, HeadMethod, HeadRef, HeadSpec, Presort, SampleSpec};
use moe_vk::{Arena, ArenaPlan, CostModel, RunMode, UploadMode};

fn params(s: &SampleSpec) -> SamplerParams {
    SamplerParams {
        temperature: s.temperature,
        top_k: s.top_k,
        top_p: s.top_p,
        min_p: s.min_p,
        logit_bias: Vec::new(),
    }
}

const KINDS: [&str; 5] = [
    "greedy",
    "temperature 1",
    "min_p 0.005",
    "top_k 20",
    "top_k 40 + min_p 0.02",
];

fn spec(kind: usize, seed: u64, position: u64) -> SampleSpec {
    let base = SampleSpec {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed,
        position,
    };
    match kind {
        0 => SampleSpec {
            temperature: 0.0,
            ..base
        },
        1 => base,
        2 => SampleSpec {
            min_p: 0.005,
            ..base
        },
        3 => SampleSpec { top_k: 20, ..base },
        _ => SampleSpec {
            temperature: 0.8,
            top_k: 40,
            min_p: 0.02,
            ..base
        },
    }
}

fn top16(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.select_nth_unstable_by(16, |a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
    order.truncate(16);
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
    order
}

fn log_sum_exp(logits: &[f32]) -> f64 {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|l| f64::from(*l - max).exp()).sum();
    f64::from(max) + sum.ln()
}

#[derive(Default, Clone, Copy)]
struct Stat {
    rows: u64,
    candidates: u64,
    max_candidates: u32,
    fallbacks: u32,
    bytes: u64,
}

fn check(cp: Checkpoint) {
    let test = format!("head, {}", cp.name());
    let Some(dir) = cp.dir(&test) else { return };
    let Some((mut gpu, mut kernels)) = common::gpu(&test) else {
        return;
    };
    let model = Model::load(&dir);
    let golden = Golden::open(cp);
    let d = model.desc.dim;
    let vocab = model.head.rows as usize;
    let twin = HeadRef::new(&model.head).unwrap();
    let pre: Vec<Presort> = [8u8, 4]
        .iter()
        .map(|b| Presort::build(&model.head, *b).unwrap())
        .collect();
    let mut plan = ArenaPlan::for_device(gpu.caps()).unwrap();
    let out = MatRef::place(&mut plan, "output", &model.head).unwrap();
    let lows: Vec<MatRef> = pre
        .iter()
        .enumerate()
        .map(|(i, p)| MatRef::place(&mut plan, &format!("output.low{i}"), &p.lowres).unwrap())
        .collect();
    let mut arena = Arena::create(&mut gpu, plan).unwrap();
    arena
        .upload(
            &mut gpu,
            &mut kernels,
            out.placement,
            &model.head.bytes(),
            UploadMode::Direct,
        )
        .unwrap();
    for (p, l) in pre.iter().zip(&lows) {
        arena
            .upload(
                &mut gpu,
                &mut kernels,
                l.placement,
                &p.lowres.bytes(),
                UploadMode::Direct,
            )
            .unwrap();
    }
    let x = gpu.create_buffer(4 * d as u64 * 4).unwrap();
    let cost = CostModel::default();
    let mut heads: Vec<Head> = pre
        .iter()
        .zip(&lows)
        .map(|(p, l)| {
            Head::new(
                &mut gpu,
                &mut kernels,
                &arena,
                HeadSpec {
                    exact: out,
                    lowres: Some(*l),
                    eps: p.eps.clone(),
                    stage: 4,
                    cap: 1024,
                    strict: true,
                    x,
                    x_base: 0,
                    screen: None,
                    rank: false,
                },
                &cost,
            )
            .unwrap()
        })
        .collect();
    let cols: Vec<usize> = golden
        .i32("vocab_cols")
        .iter()
        .map(|c| *c as usize)
        .collect();
    let full_bytes = vocab as u64 * d as u64 * 2;
    // [kind][method: full, 8 bit, 4 bit]
    let mut stats = [[Stat::default(); 3]; 5];
    let mut top16_differ = 0;
    let mut logit_rows = 0;
    let mut worst = [0f64; 3];
    for (prefix, seq, sample_rows) in [
        ("fp8", "s3", true),
        ("fp8", "s8", true),
        ("fp8", "s64", true),
        ("bf16", "s8", false),
        ("fp8", "s2304", false),
    ] {
        let name = |q: &str| format!("{prefix}.{seq}.{q}");
        let hidden = golden.f32(&name("hidden"));
        let positions: Vec<usize> = if seq == "s2304" {
            golden
                .i32(&name("logits_positions"))
                .iter()
                .map(|p| *p as usize)
                .collect()
        } else {
            (0..hidden.len() / d).collect()
        };
        let all_lse = golden.f32(&name("logsumexp"));
        let (mut lse, mut lse_want, mut at_cols, mut top_logits) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let has_top = seq != "s2304" || prefix == "fp8";
        let want_ids = if has_top {
            golden.i32(&name("top16_ids"))
        } else {
            Vec::new()
        };
        for (chunk_index, chunk) in positions.chunks(4).enumerate() {
            let live = chunk.len();
            let mut xs = Vec::new();
            for p in chunk {
                xs.extend_from_slice(&hidden[p * d..(p + 1) * d]);
            }
            gpu.write_f32(x, 0, &xs).unwrap();
            heads[0]
                .logits(&mut gpu, live as u32, RunMode::Batched)
                .unwrap();
            let mut rows = Vec::new();
            for (j, p) in chunk.iter().enumerate() {
                let l = heads[0].read_logits(&gpu, j as u32).unwrap();
                if (chunk_index + j) % 3 == 0 {
                    let want = twin.logits(&xs[j * d..(j + 1) * d]);
                    assert!(
                        l.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "{}: logits of position {p} differ from the host twin",
                        name("")
                    );
                }
                lse.push(log_sum_exp(&l) as f32);
                lse_want.push(all_lse[*p]);
                at_cols.extend(cols.iter().map(|c| l[*c]));
                let top = top16(&l);
                let row = chunk_index * 4 + j;
                let ids = &want_ids[row * 16..(row + 1) * 16];
                assert_eq!(top[0] as i32, ids[0], "{}: top-1 at position {p}", name(""));
                top16_differ += usize::from(top.iter().zip(ids).any(|(a, b)| *a as i32 != *b));
                top_logits.extend(top.iter().map(|t| l[*t]));
                rows.push(l);
                logit_rows += 1;
            }
            if !sample_rows {
                continue;
            }
            for (kind, per_kind) in stats.iter_mut().enumerate() {
                let ss: Vec<SampleSpec> = chunk
                    .iter()
                    .map(|p| spec(kind, 7 + *p as u64 / 5, *p as u64))
                    .collect();
                for (m, method) in [
                    HeadMethod::Full,
                    HeadMethod::Presorted,
                    HeadMethod::Presorted,
                ]
                .iter()
                .enumerate()
                {
                    let head = &mut heads[m.saturating_sub(1)];
                    let (res, pass) = head
                        .sample(&mut gpu, *method, &ss, &[], RunMode::Batched)
                        .unwrap();
                    let st = &mut per_kind[m];
                    st.fallbacks += pass.fallbacks;
                    st.bytes += pass.exact_bytes + pass.bound_bytes;
                    for (j, c) in res.iter().enumerate() {
                        let want =
                            sample(&rows[j], &params(&ss[j]), ss[j].seed, ss[j].position).unwrap();
                        assert_eq!(
                            c.token,
                            Some(want.token),
                            "{} {:?} {:?}",
                            name(""),
                            method,
                            ss[j]
                        );
                        assert_eq!(
                            c.score.to_bits(),
                            want.score.to_bits(),
                            "{:?} {:?}",
                            method,
                            ss[j]
                        );
                        st.rows += 1;
                        if m == 0 || c.method == HeadMethod::Presorted {
                            st.candidates += u64::from(c.candidates);
                            st.max_candidates = st.max_candidates.max(c.candidates);
                        }
                    }
                }
            }
        }
        let devs = [
            deviation(&lse, &lse_want),
            deviation(&at_cols, &golden.f32(&name("logits_cols"))),
            deviation(&top_logits, &golden.f32(&name("top16_logits"))),
        ];
        for (w, v) in worst.iter_mut().zip(devs) {
            *w = w.max(v);
        }
        assert!(
            devs.iter().all(|v| *v < TOLERANCE),
            "{}: {devs:?}",
            name("")
        );
    }
    println!(
        "{}: {logit_rows} logit rows: log-sum-exp {:.2e}, logits at 512 columns {:.2e}, top-16 logits {:.2e} of rms; top-1 identical, {top16_differ} rows with another order inside the top 16",
        cp.name(),
        worst[0],
        worst[1],
        worst[2]
    );
    for (m, label) in [
        "full head",
        "presorted, 8-bit copy",
        "presorted, 4-bit copy",
    ]
    .iter()
    .enumerate()
    {
        for (kind, per_kind) in stats.iter().enumerate() {
            let st = per_kind[m];
            let decided = (st.rows - u64::from(st.fallbacks).min(st.rows)).max(1);
            println!(
                "{}: {label:22} {:22} {} rows identical to the sampler; candidates mean {:8.1} max {:5}; fell back {:3} rows; bytes read {:5.1} % of the full head",
                cp.name(),
                KINDS[kind],
                st.rows,
                st.candidates as f64 / decided as f64,
                st.max_candidates,
                st.fallbacks,
                100.0 * st.bytes as f64
                    / ((st.rows as f64 / 4.0).ceil().max(1.0) * full_bytes as f64),
            );
        }
    }
    for h in heads.drain(..) {
        h.free(&mut gpu);
    }
}

#[test]
fn tiny_head_matches_golden_values_and_the_sampler() {
    check(Checkpoint::Tiny);
}

#[test]
fn tiny_x32_head_matches_golden_values_and_the_sampler() {
    check(Checkpoint::TinyX32);
}
