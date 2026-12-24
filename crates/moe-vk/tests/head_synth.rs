//! Output head on synthetic weights: emulated arithmetic and noise against
//! `moe-sample`, logits against the host twin, and all three methods
//! against the sampler of `moe-sample`.

mod common;

use moe_sample::{SamplerParams, noise, noise_bits, sample, sample_sparse};
use moe_vk::attn::MatRef;
use moe_vk::head::{
    Fallback, Head, HeadChoice, HeadMethod, HeadRef, HeadSpec, Presort, SampleSpec, probe,
};
use moe_vk::mathfn_attn::{NoiseKeys, gumbel_key};
use moe_vk::synth::{Rng, random_matrix, random_vec};
use moe_vk::{
    Arena, ArenaPlan, BufferId, CostModel, Gpu, Kernels, RunMode, UploadMode, WeightFormat,
};

fn pair(v: u64) -> [u32; 2] {
    [v as u32, (v >> 32) as u32]
}

fn join(lo: u32, hi: u32) -> u64 {
    u64::from(lo) | (u64::from(hi) << 32)
}

#[test]
fn emulated_binary64_and_noise_are_bit_exact() {
    let Some((mut gpu, mut kernels)) = common::gpu("head probe") else {
        return;
    };
    let mut rng = Rng(11);
    // Noise bits and Gumbel variates.
    let mut records = Vec::new();
    let mut cases = Vec::new();
    for i in 0..6000u64 {
        let (seed, position) = match i % 3 {
            0 => (i, i * 7),
            1 => (rng.next_u64(), rng.next_u64()),
            _ => (0xDEAD_BEEF, 123_456 + i),
        };
        let token = if i % 5 == 0 {
            rng.next_u64() as u32
        } else {
            (rng.next_u64() % 262_144) as u32
        };
        let keys = NoiseKeys::new(seed, position);
        records.extend([0, token]);
        records.extend(pair(keys.coarse));
        records.extend(pair(keys.fine));
        records.extend([0, 0]);
        cases.push((seed, position, token));
    }
    let out = probe(&mut gpu, &mut kernels, &records).unwrap();
    for (i, (seed, position, token)) in cases.iter().enumerate() {
        let o = &out[i * 8..];
        let bits = noise_bits(*seed, *position, *token);
        assert_eq!(
            join(o[0], o[1]),
            bits,
            "noise bits {seed} {position} {token}"
        );
        assert_eq!(
            join(o[2], o[3]),
            noise(*seed, *position, *token).to_bits(),
            "gumbel {seed} {position} {token}"
        );
        assert_eq!(o[4], gumbel_key(bits));
        assert_eq!(o[5], (bits >> 32) as u32);
    }
    // Extreme bit patterns go through the same function on the host.
    assert_eq!(
        noise(0, 0, 0).to_bits(),
        NoiseKeys::new(0, 0).gumbel(0).to_bits()
    );

    // Sum, product, quotient, comparison of normal numbers.
    let mut records = Vec::new();
    let mut cases = Vec::new();
    let value = |rng: &mut Rng, i: u64| -> f64 {
        let mant = f64::from_bits((rng.next_u64() >> 12) | 0x3ff0_0000_0000_0000);
        let exp = match i % 4 {
            0 => 0,
            1 => (rng.next_u64() % 9) as i32 - 4,
            2 => (rng.next_u64() % 121) as i32 - 60,
            _ => (rng.next_u64() % 3) as i32 - 1,
        };
        let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        let v = sign * mant * 2f64.powi(exp);
        match i % 53 {
            0 => 0.0,
            1 => 1.0,
            2 => v.round(),
            _ => v,
        }
    };
    for i in 0..8000u64 {
        let a = value(&mut rng, i);
        let mut b = value(&mut rng, i / 2);
        if i % 7 == 0 {
            // Nearly cancelling pairs.
            b = -a * (1.0 + (rng.next_u64() % 5) as f64 * f64::EPSILON);
        }
        if i % 11 == 0 {
            b = a;
        }
        records.extend([1, 0]);
        records.extend(pair(a.to_bits()));
        records.extend(pair(b.to_bits()));
        records.extend([0, 0]);
        cases.push((a, b));
    }
    let out = probe(&mut gpu, &mut kernels, &records).unwrap();
    let same =
        |got: u64, want: f64| got == want.to_bits() || (want == 0.0 && f64::from_bits(got) == 0.0);
    for (i, (a, b)) in cases.iter().enumerate() {
        let o = &out[i * 8..];
        assert!(same(join(o[0], o[1]), a + b), "{a:e} + {b:e}");
        assert!(same(join(o[2], o[3]), a * b), "{a:e} * {b:e}");
        if *b != 0.0 {
            assert!(same(join(o[4], o[5]), a / b), "{a:e} / {b:e}");
        }
        let cmp = if a < b {
            0
        } else if a == b {
            1
        } else {
            2
        };
        assert_eq!(o[6], cmp, "{a:e} <=> {b:e}");
    }
    // Widening of floats (subnormals included) and conversion of integers.
    let mut records = Vec::new();
    let mut cases = Vec::new();
    for i in 0..4000u64 {
        let f = match i % 4 {
            0 => f32::from_bits(rng.next_u64() as u32 & 0x807f_ffff),
            1 => f32::from_bits((rng.next_u64() as u32) % 0x7f80_0000),
            2 => -f32::from_bits((rng.next_u64() as u32) % 0x7f80_0000),
            _ => [0.0, -0.0, 1.0, f32::MAX, f32::MIN_POSITIVE, 1e-45][(i / 4 % 6) as usize],
        };
        let v = match i % 3 {
            0 => rng.next_u64(),
            1 => rng.next_u64() >> (rng.next_u64() % 64),
            _ => [
                0,
                1,
                u64::MAX,
                1 << 53,
                (1 << 53) + 1,
                (1 << 54) + 2,
                u64::MAX - 1023,
            ][(i / 3 % 7) as usize],
        };
        records.extend([2, f.to_bits()]);
        records.extend(pair(v));
        records.extend([0, 0, 0, 0]);
        cases.push((f, v));
    }
    let out = probe(&mut gpu, &mut kernels, &records).unwrap();
    for (i, (f, v)) in cases.iter().enumerate() {
        let o = &out[i * 8..];
        assert_eq!(
            join(o[0], o[1]),
            f64::from(*f).to_bits(),
            "widening of {f:e}"
        );
        assert_eq!(join(o[2], o[3]), (*v as f64).to_bits(), "conversion of {v}");
    }
}

const VOCAB: u32 = 8192 + 320;
const DIM: u32 = 96;

struct Rig {
    gpu: Gpu,
    #[allow(dead_code)]
    kernels: Kernels,
    #[allow(dead_code)]
    arena: Arena,
    head: Head,
    twin: HeadRef,
    x: BufferId,
}

fn rig(test: &str, cap: u32, bits: u8) -> Option<Rig> {
    let (mut gpu, mut kernels) = common::gpu(test)?;
    let exact = random_matrix(WeightFormat::BF16, VOCAB, DIM, 3);
    let pre = Presort::build(&exact, bits).unwrap();
    let mut plan = ArenaPlan::for_device(gpu.caps()).unwrap();
    let e = MatRef::place(&mut plan, "head", &exact).unwrap();
    let l = MatRef::place(&mut plan, "head.low", &pre.lowres).unwrap();
    let mut arena = Arena::create(&mut gpu, plan).unwrap();
    arena
        .upload(
            &mut gpu,
            &mut kernels,
            e.placement,
            &exact.bytes(),
            UploadMode::Direct,
        )
        .unwrap();
    arena
        .upload(
            &mut gpu,
            &mut kernels,
            l.placement,
            &pre.lowres.bytes(),
            UploadMode::Direct,
        )
        .unwrap();
    let x = gpu.create_buffer(8 * u64::from(DIM) * 4).unwrap();
    let head = Head::new(
        &mut gpu,
        &mut kernels,
        &arena,
        HeadSpec {
            exact: e,
            lowres: Some(l),
            eps: pre.eps.clone(),
            stage: 4,
            cap,
            strict: true,
            x,
            x_base: 0,
            screen: None,
            rank: false,
        },
        &CostModel::default(),
    )
    .unwrap();
    let twin = HeadRef::new(&exact).unwrap();
    Some(Rig {
        gpu,
        kernels,
        arena,
        head,
        twin,
        x,
    })
}

fn params(s: &SampleSpec) -> SamplerParams {
    SamplerParams {
        temperature: s.temperature,
        top_k: s.top_k,
        top_p: s.top_p,
        min_p: s.min_p,
        logit_bias: Vec::new(),
    }
}

/// A hidden state whose logits have a few clear leaders (like a language
/// model) or none at all.
fn hidden(twin: &HeadRef, seed: u64, peaked: bool) -> Vec<f32> {
    let mut h = random_vec(DIM as usize, 1.0, seed);
    if peaked {
        // Push the state towards the rows of a few tokens.
        for t in [17usize, 4000, 8200, 300 + (seed % 100) as usize] {
            let l0 = twin.logit(t, &h);
            let mut e = vec![0f32; DIM as usize];
            for (c, ec) in e.iter_mut().enumerate() {
                let mut one = vec![0f32; DIM as usize];
                one[c] = 1.0;
                *ec = twin.logit(t, &one);
            }
            let _ = l0;
            for (hc, ec) in h.iter_mut().zip(&e) {
                *hc += ec * (60.0 + (seed % 7) as f32 * 20.0);
            }
        }
    }
    h
}

fn specs(i: u64) -> SampleSpec {
    let base = SampleSpec {
        temperature: 1.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        seed: 40 + i / 3,
        position: i * 13,
    };
    match i % 9 {
        0 => SampleSpec {
            temperature: 0.0,
            ..base
        },
        1 => base,
        2 => SampleSpec {
            temperature: 0.7,
            ..base
        },
        3 => SampleSpec {
            min_p: 0.005,
            ..base
        },
        4 => SampleSpec {
            temperature: 1.3,
            min_p: 0.05,
            ..base
        },
        5 => SampleSpec { top_k: 20, ..base },
        6 => SampleSpec {
            temperature: 0.8,
            top_k: 1,
            ..base
        },
        7 => SampleSpec {
            top_k: 50,
            min_p: 0.02,
            ..base
        },
        _ => SampleSpec {
            temperature: 4.0,
            top_k: 100,
            ..base
        },
    }
}

fn check(c: &HeadChoice, logits: &[f32], s: &SampleSpec, what: &str) {
    let want = sample(logits, &params(s), s.seed, s.position).unwrap();
    assert_eq!(c.fallback, None, "{what}: {s:?}");
    assert_eq!(c.token, Some(want.token), "{what}: {s:?}");
    assert_eq!(
        c.score.to_bits(),
        want.score.to_bits(),
        "{what}: score of {s:?}"
    );
}

#[test]
fn all_methods_return_the_token_of_the_sampler() {
    let Some(mut rig) = rig("head methods", 512, 8) else {
        return;
    };
    let d = DIM as usize;
    let (mut cand_full, mut cand_pre, mut evaluated, mut rows, mut pre_fallbacks) =
        (0u64, 0u64, 0u64, 0u64, 0u32);
    let mut pre_bytes = (0u64, 0u64);
    for round in 0..24u64 {
        let live = [4usize, 1, 3, 2][round as usize % 4];
        let mut xs = Vec::new();
        for j in 0..live {
            xs.extend(hidden(&rig.twin, round * 10 + j as u64, round % 3 != 0));
        }
        rig.gpu.write_f32(rig.x, 0, &xs).unwrap();
        let ss: Vec<SampleSpec> = (0..live).map(|j| specs(round * 4 + j as u64)).collect();
        // Full: logits bit-identical to the twin, token and score to the sampler.
        let (full, pass) = rig
            .head
            .sample(&mut rig.gpu, HeadMethod::Full, &ss, &[], RunMode::Batched)
            .unwrap();
        assert_eq!(pass.exact_rows, u64::from(VOCAB));
        let mut logits = Vec::new();
        for j in 0..live {
            let l = rig.head.read_logits(&rig.gpu, j as u32).unwrap();
            let want = rig.twin.logits(&xs[j * d..(j + 1) * d]);
            assert!(
                l.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()),
                "logits of row {j}"
            );
            check(&full[j], &l, &ss[j], "full");
            cand_full += u64::from(full[j].candidates);
            evaluated += u64::from(full[j].scores_evaluated);
            // Confidence is the softmax probability of the token.
            let z: f64 = l
                .iter()
                .map(|v| f64::from(*v - full[j].max_logit).exp())
                .sum();
            let p = f64::from(l[full[j].token.unwrap() as usize] - full[j].max_logit).exp() / z;
            assert!(
                (f64::from(full[j].confidence) - p).abs() < 1e-4 * p.max(1e-3),
                "confidence {} against {p}",
                full[j].confidence
            );
            logits.push(l);
            rows += 1;
        }
        // Presorted: the same token and score in every case.
        let (pre, pass) = rig
            .head
            .sample(
                &mut rig.gpu,
                HeadMethod::Presorted,
                &ss,
                &[],
                RunMode::Batched,
            )
            .unwrap();
        for j in 0..live {
            check(&pre[j], &logits[j], &ss[j], "presorted");
            assert_eq!(pre[j].token, full[j].token);
            if pre[j].method == HeadMethod::Presorted {
                cand_pre += u64::from(pre[j].candidates);
            }
        }
        pre_fallbacks += pass.fallbacks;
        pre_bytes.0 += pass.exact_bytes + pass.bound_bytes;
        pre_bytes.1 += u64::from(VOCAB) * u64::from(DIM) * 2;
        // Short list: the sampler on the listed tokens.
        let mut rng = Rng(round);
        let mut list: Vec<u32> = (0..300)
            .map(|_| (rng.next_u64() % u64::from(VOCAB)) as u32)
            .collect();
        list.extend([17, 4000, 8200]);
        list.sort_unstable();
        list.dedup();
        let (short, pass) = rig
            .head
            .sample(
                &mut rig.gpu,
                HeadMethod::Shortlist,
                &ss,
                &list,
                RunMode::Batched,
            )
            .unwrap();
        assert_eq!(pass.exact_rows, (live * list.len()) as u64);
        for j in 0..live {
            let sub: Vec<f32> = list.iter().map(|t| logits[j][*t as usize]).collect();
            let want =
                sample_sparse(&list, &sub, &params(&ss[j]), ss[j].seed, ss[j].position).unwrap();
            assert_eq!(short[j].token, Some(want.token), "short list {:?}", ss[j]);
            assert_eq!(short[j].score.to_bits(), want.score.to_bits());
        }
    }
    println!(
        "head, synthetic {VOCAB} x {DIM}: {rows} rows; candidates per row: full {:.1}, presorted (8 bit) {:.1}; exact scores per row {:.2}; presorted fell back {pre_fallbacks} times and read {:.1} % of the bytes of the full head",
        cand_full as f64 / rows as f64,
        cand_pre as f64 / rows as f64,
        evaluated as f64 / rows as f64,
        100.0 * pre_bytes.0 as f64 / pre_bytes.1 as f64
    );
}

#[test]
fn fall_backs_are_reported_and_leave_the_logits() {
    let Some(mut rig) = rig("head fallbacks", 64, 4) else {
        return;
    };
    let d = DIM as usize;
    let mut xs = hidden(&rig.twin, 5, true);
    xs.extend(vec![0f32; d]); // all logits equal: more ties than the list holds
    xs.extend(hidden(&rig.twin, 6, false));
    rig.gpu.write_f32(rig.x, 0, &xs).unwrap();
    let top_p = SampleSpec {
        top_p: 0.9,
        ..specs(1)
    };
    let ss = [top_p, SampleSpec::greedy(), specs(3)];
    for method in [HeadMethod::Full, HeadMethod::Presorted] {
        let (res, pass) = rig
            .head
            .sample(&mut rig.gpu, method, &ss, &[], RunMode::Measured)
            .unwrap();
        assert_eq!(
            (res[0].token, res[0].fallback),
            (None, Some(Fallback::LogitsToCpu))
        );
        assert_eq!(
            (res[1].token, res[1].fallback),
            (None, Some(Fallback::CandidateOverflow))
        );
        for j in 0..3 {
            let l = rig.head.read_logits(&rig.gpu, j as u32).unwrap();
            let want = rig.twin.logits(&xs[j * d..(j + 1) * d]);
            assert!(l.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
            if j == 2 {
                check(&res[2], &l, &ss[2], "row beside fall-backs");
            }
        }
        // The host finishes the rows the device handed back.
        let l1 = rig.head.read_logits(&rig.gpu, 1).unwrap();
        assert_eq!(sample(&l1, &params(&ss[1]), 0, 0).unwrap().token, 0);
        assert!(pass.stats.dispatches > 0);
    }
    // A short list with a host-only row still leaves full logits behind.
    let (res, _) = rig
        .head
        .sample(
            &mut rig.gpu,
            HeadMethod::Shortlist,
            &ss[..1],
            &[1, 2, 3],
            RunMode::Measured,
        )
        .unwrap();
    assert_eq!(res[0].fallback, Some(Fallback::LogitsToCpu));
    assert!(
        rig.head
            .sample(
                &mut rig.gpu,
                HeadMethod::Shortlist,
                &ss[..1],
                &[],
                RunMode::Measured
            )
            .is_err()
    );
    assert!(
        rig.head
            .sample(
                &mut rig.gpu,
                HeadMethod::Shortlist,
                &ss[..1],
                &[VOCAB],
                RunMode::Measured
            )
            .is_err()
    );
}

/// The head reads the rows the stages in front of it wrote: in a pass, its
/// first stage waits for them (a property of the stages, not of a name).
#[test]
fn pass_stages_start_behind_a_barrier() {
    let Some(r) = rig("pass_stages_start_behind_a_barrier", 64, 8) else {
        return;
    };
    let (stages, _) = r.head.pass_stages();
    match stages.first() {
        Some(moe_vk::seq::Stage::Work(w)) => assert!(w.barrier_before, "{}", w.label),
        other => panic!("first stage of the head: {other:?}"),
    }
}
