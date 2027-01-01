//! Kernel variants of the search: index replay against the buffers (host
//! only), and every variant against its twin on a real device (skipped
//! without one). Exact variants must return the twin's bits.

mod common;

use moe_vk::BufferId;
use moe_vk::expert_ref::ExpertShape;
use moe_vk::kernelgen::WeightFormat;
use moe_vk::synth::random_experts;
use moe_vk::variant::dense::DenseVariant;
use moe_vk::variant::expert::{ExpertBuffers, ExpertVariant, Tables, WorkLimits};
use moe_vk::variant::rig::{Ledger, Mode, Pipelines, Step, check_spans_with};
use moe_vk::variant::search::{self, DenseRig, ExpertPool, ExpertRig};
use moe_vk::variant::{dense as vd, expert as ve};

fn shapes() -> Vec<ExpertShape> {
    let mut v = vec![
        ExpertShape {
            latent: 64,
            hidden: 128,
            top_k: 4,
        },
        ExpertShape {
            latent: 96,
            hidden: 320,
            top_k: 3,
        },
    ];
    if let Some(s) = tiny_shape() {
        v.push(s);
    }
    v
}

/// The expert shape of the tiny model, from its `params.json`.
fn tiny_shape() -> Option<ExpertShape> {
    let dir = std::env::var_os("MOE_TINY_MODEL_DIR")?;
    let text = std::fs::read_to_string(std::path::Path::new(&dir).join("params.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let moe = v.get("moe")?;
    let get = |k: &str| moe.get(k)?.as_u64().map(|x| x as u32);
    Some(ExpertShape {
        latent: get("expert_latent_dim")?,
        hidden: get("expert_hidden_dim")?,
        top_k: get("num_experts_per_tok")?,
    })
}

const REAL: ExpertShape = ExpertShape {
    latent: 768,
    hidden: 4096,
    top_k: 10,
};

/// Replays every dispatch of every variant in the real shape against
/// buffers of the sizes the rig allocates; then shrinks each buffer by one
/// word and expects the replay to notice.
#[test]
fn index_replay_fits_the_buffers_in_the_real_shape() {
    let pool = 256u32;
    for stage in [1u32, 2, 4, 8] {
        let sizes = ExpertBuffers::sizes(REAL, stage);
        let b = ExpertBuffers {
            ctl: BufferId(0),
            pool: BufferId(1),
            x: BufferId(2),
            hidden: BufferId(3),
            part: BufferId(4),
            mask: BufferId(5),
            tables: BufferId(6),
            y: BufferId(7),
        };
        let sets = 4u64;
        let set_words = u64::from(Tables::set_words(REAL, stage));
        let mut words = [
            search::CTL_WORDS,
            u64::from(pool) * u64::from(REAL.record_words()),
            sizes[0].1,
            sizes[1].1,
            sizes[2].1,
            sizes[3].1,
            set_words * sets,
            sizes[4].1,
        ];
        let limits = WorkLimits {
            hidden: words[3] as u32,
            mask: words[5] as u32,
            part: words[4] as u32,
            y: words[7] as u32,
        };
        // Worst case: every row its own ten experts, the last ones of the pool.
        let sel: Vec<u32> = (0..stage * REAL.top_k).map(|i| pool - 1 - i).collect();
        let w = vec![0.1f32; sel.len()];
        let t = Tables::build(REAL, stage, pool, &sel, &w, stage).unwrap();
        for (name, v) in ExpertVariant::catalogue() {
            for s in 0..sets as u32 {
                let tbase = s * set_words as u32;
                let steps = v.steps(limits, REAL, &b, &t, tbase).unwrap();
                for st in &steps {
                    let Step::Dispatch(d) = st else { continue };
                    let spans = v.spans(REAL, d, &t, search::CTL_WORDS);
                    let ok = check_spans_with(&|id| Ok(words[id.0 as usize]), d, &spans, name);
                    assert!(ok.is_ok(), "{name} r{stage}: {ok:?}");
                }
            }
            // The replay must notice any buffer that is one word shorter
            // than the furthest word it reaches.
            let mut reach = [0u64; 8];
            for s in 0..sets as u32 {
                for st in v.steps(limits, REAL, &b, &t, s * set_words as u32).unwrap() {
                    let Step::Dispatch(d) = st else { continue };
                    for sp in v.spans(REAL, &d, &t, search::CTL_WORDS) {
                        let id = d.buffers[sp.binding].0 as usize;
                        reach[id] = reach[id].max(sp.end);
                    }
                }
            }
            for id in 1..words.len() {
                if reach[id] == 0 {
                    continue;
                }
                let saved = words[id];
                words[id] = reach[id] - 1;
                let caught = (0..sets as u32).any(|s| {
                    v.steps(limits, REAL, &b, &t, s * set_words as u32)
                        .unwrap()
                        .iter()
                        .any(|st| {
                            let Step::Dispatch(d) = st else { return false };
                            let spans = v.spans(REAL, d, &t, search::CTL_WORDS);
                            check_spans_with(&|x| Ok(words[x.0 as usize]), d, &spans, name).is_err()
                        })
                });
                words[id] = saved;
                assert!(caught, "{name} r{stage}: buffer {id} too short, not caught");
            }
        }
    }
}

#[test]
fn dense_index_replay_fits_in_the_real_shapes() {
    for (rows, cols) in [(9216u32, 3072u32), (18528, 3072), (100, 96)] {
        for stage in [1u32, 2, 4, 8] {
            for (name, v) in DenseVariant::catalogue() {
                let f = WeightFormat::FP8;
                let row_words = u64::from(f.row_words(cols));
                let x_words = if v.rowvec() {
                    u64::from(cols * 4 * vd::rowvec_width(stage))
                } else {
                    u64::from(stage * cols)
                };
                let mut words = [
                    search::CTL_WORDS,
                    u64::from(rows) * row_words,
                    x_words,
                    u64::from(stage * rows),
                ];
                let d = vd::dispatch(
                    v,
                    stage,
                    rows,
                    cols,
                    stage,
                    [BufferId(0), BufferId(1), BufferId(2), BufferId(3)],
                    0,
                    words[3] as u32,
                );
                let spans = vd::spans(v, f, stage, cols, stage, &d, search::CTL_WORDS);
                assert!(check_spans_with(&|id| Ok(words[id.0 as usize]), &d, &spans, name).is_ok());
                for shrink in 1..4 {
                    words[shrink] -= 1;
                    let bad = check_spans_with(&|id| Ok(words[id.0 as usize]), &d, &spans, name);
                    assert!(
                        bad.is_err(),
                        "{name} {rows}x{cols} r{stage} buffer {shrink}"
                    );
                    words[shrink] += 1;
                }
            }
        }
    }
}

#[test]
fn every_variant_kernel_is_generated() {
    for (_, v) in ExpertVariant::catalogue() {
        for stage in [1, 2, 4, 8] {
            for skip in [false, true] {
                for mode in Mode::ALL {
                    let r = ve::kernels(v, REAL, stage, skip, mode);
                    let probes_allowed = !matches!(
                        v,
                        ExpertVariant::Split {
                            up: ve::Up::Std { .. },
                            ..
                        } | ExpertVariant::Split {
                            down: ve::Down::Std,
                            ..
                        }
                    );
                    assert_eq!(r.is_ok(), mode == Mode::Full || probes_allowed);
                }
            }
        }
    }
}

/// The nibble table of the table decoder against the definition of E2M1.
#[test]
fn table_decoder_gives_the_bits_of_the_field_decoder() {
    for code in 0u32..16 {
        let mag2 = (0xC864_3210u32 >> ((code & 7) * 4)) & 15;
        let v = f32::from_bits((mag2 as f32 * 0.5).to_bits() | ((code & 8) << 28));
        let want = moe_twin::numeric::e2m1(code as u8);
        assert_eq!(v.to_bits(), want.to_bits(), "code {code}");
    }
}

#[test]
fn expert_variants_match_their_twins_on_the_device() {
    let Some((mut gpu, mut kernels)) = common::gpu_with_integer_dot("variant experts") else {
        return;
    };
    let mut ledger = Ledger::search();
    let mut pipes = Pipelines::default();
    for shape in shapes() {
        for skip in [false, true] {
            let distinct = random_experts(shape, 5, 0x51, skip.then_some(0.85));
            let pool = ExpertPool::new(&mut gpu, &mut ledger, distinct, 12).unwrap();
            for stage in [1u32, 2, 4, 8] {
                for same in [true, false] {
                    let rig = ExpertRig::new(
                        &mut gpu,
                        &mut ledger,
                        &pool,
                        stage,
                        2,
                        0x77 + u64::from(stage),
                        same,
                        skip,
                    )
                    .unwrap();
                    for (name, v) in ExpertVariant::catalogue() {
                        // Slices must divide the hidden width.
                        if v.check(shape).is_err() {
                            continue;
                        }
                        let order = v.order(shape);
                        let (want, _) = rig.twin(&pool, order);
                        let srcs = ve::kernels(v, shape, stage, skip, Mode::Full).unwrap();
                        let p =
                            search::pipelines(&mut gpu, &mut kernels, &mut pipes, &srcs).unwrap();
                        let c = rig.check(&mut gpu, &p, v, &want, true).unwrap();
                        assert!(
                            c.ok,
                            "{name} {} r{stage} skip {skip} same {same}: {} of {} bits equal, worst {}",
                            shape.name(),
                            c.bit_equal,
                            c.values,
                            c.worst_vs_tol
                        );
                        // The probes run without faults.
                        for mode in [Mode::LaunchOnly, Mode::LoadOnly, Mode::ComputeOnly] {
                            if let Ok(srcs) = ve::kernels(v, shape, stage, skip, mode) {
                                let p =
                                    search::pipelines(&mut gpu, &mut kernels, &mut pipes, &srcs)
                                        .unwrap();
                                let (steps, _) = rig.steps(&gpu, v, 1, None).unwrap();
                                moe_vk::variant::rig::submit(&mut gpu, &p, 1, &mut |_| {
                                    steps.clone()
                                })
                                .unwrap();
                            }
                        }
                    }
                    rig.free(&mut gpu, &mut ledger);
                }
            }
            pool.free(&mut gpu, &mut ledger);
        }
    }
    assert_eq!(ledger.held, 0);
}

#[test]
fn dense_variants_match_their_twins_on_the_device() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant dense") else {
        return;
    };
    let mut ledger = Ledger::search();
    let mut pipes = Pipelines::default();
    let mut forms = vec![
        (WeightFormat::FP8, 100u32, 3072u32),
        (WeightFormat::int(4), 37, 96),
        (WeightFormat::int(5), 19, 160),
        (WeightFormat::MXFP4, 64, 2048),
        (WeightFormat::BF16, 23, 64),
    ];
    if let Some(s) = tiny_shape() {
        forms.push((WeightFormat::FP8, s.hidden, s.latent));
    }
    for (format, rows, cols) in forms {
        let rig = DenseRig::new(&mut gpu, &mut ledger, format, rows, cols, 2, 0x99).unwrap();
        for stage in [1u32, 2, 4, 8] {
            let plain = rig.twin(stage, false);
            let fused = rig.twin(stage, true);
            for (name, v) in DenseVariant::catalogue() {
                if v.needs_subgroup_32() && gpu.caps().subgroup_size < 32 {
                    continue;
                }
                let want = if v.same_bits_as_standard() {
                    &plain
                } else {
                    &fused
                };
                // The word decoder exists for FP8 only.
                let Ok(src) = vd::kernel(v, format, cols, stage, Mode::Full) else {
                    continue;
                };
                let p = search::pipelines(&mut gpu, &mut kernels, &mut pipes, &[src]).unwrap();
                let c = rig.check(&mut gpu, &p, v, stage, want).unwrap();
                assert!(
                    c.ok,
                    "{name} {} {rows}x{cols} r{stage}: {} of {} bits equal",
                    format.name(),
                    c.bit_equal,
                    c.values
                );
                for mode in [Mode::LaunchOnly, Mode::LoadOnly, Mode::ComputeOnly] {
                    if let Ok(src) = vd::kernel(v, format, cols, stage, mode) {
                        let p =
                            search::pipelines(&mut gpu, &mut kernels, &mut pipes, &[src]).unwrap();
                        let (steps, _) = rig.steps(&gpu, v, stage, 1, None).unwrap();
                        moe_vk::variant::rig::submit(&mut gpu, &p, 1, &mut |_| steps.clone())
                            .unwrap();
                    }
                }
            }
        }
        rig.free(&mut gpu, &mut ledger);
    }
    assert_eq!(ledger.held, 0);
}

/// binary16 bits to binary32 (subnormal halves included), as `unpackHalf2x16`.
fn half(h: u32) -> f32 {
    let s = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = (h >> 10) & 31;
    let m = (h & 1023) as f32;
    let v = if e == 0 {
        m / 1024.0 * 2f32.powi(-14)
    } else {
        (1.0 + m / 1024.0) * 2f32.powi(e as i32 - 15)
    };
    s * v
}

/// The bit placement of the word decoders against the definitions of
/// E2M1 and E4M3, for every code.
#[test]
fn word_decoders_give_the_bits_of_the_field_decoders() {
    for code in 0u32..16 {
        let h = ((code << 12) & 0x8000) | ((code << 9) & 0x0E00);
        let v = half(h) * 16384.0;
        let want = moe_twin::numeric::e2m1(code as u8);
        assert_eq!(v.to_bits(), want.to_bits(), "e2m1 code {code}");
    }
    for code in 0u32..256 {
        if code & 0x7F == 0x7F {
            continue;
        }
        let h = ((code << 8) & 0x8000) | ((code << 7) & 0x3F80);
        let v = half(h) * 256.0;
        let want = moe_twin::numeric::e4m3(code as u8);
        assert_eq!(v.to_bits(), want.to_bits(), "e4m3 code {code}");
    }
}
