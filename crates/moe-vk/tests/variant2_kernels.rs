//! Second-round kernel variants: index replay against the buffers (host
//! only) and every variant bit for bit against its twin on a real device
//! (skipped without one).

mod common;

use moe_twin::variant2::chunks;
use moe_vk::BufferId;
use moe_vk::expert_ref::ExpertShape;
use moe_vk::synth::random_experts;
use moe_vk::variant::expert::{ExpertBuffers, ExpertVariant, Tables};
use moe_vk::variant::rig::{Ledger, Mode, Pipelines, Step, check_spans_with, submit};
use moe_vk::variant::search::pipelines;
use moe_vk::variant2::expert::{self as v2e, Buffers2, Limits2, V2};
use moe_vk::variant2::probe;
use moe_vk::variant2::search::{CTL_WORDS, Contender, Pool2, Rig2};

const REAL: ExpertShape = ExpertShape {
    latent: 768,
    hidden: 4096,
    top_k: 10,
};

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

/// Buffer ids 0..9 and their sizes in words as [`Rig2::new`] allocates them.
fn host_buffers(shape: ExpertShape, stage: u32, pool: u32, sets: u64) -> (Buffers2, [u64; 9]) {
    let sizes = ExpertBuffers::sizes(shape, stage);
    let slots = u64::from(stage * shape.top_k);
    let b = Buffers2 {
        b: ExpertBuffers {
            ctl: BufferId(0),
            pool: BufferId(1),
            x: BufferId(2),
            hidden: BufferId(3),
            part: BufferId(4),
            mask: BufferId(5),
            tables: BufferId(6),
            y: BufferId(7),
        },
        uppart: BufferId(8),
    };
    let words = [
        CTL_WORDS,
        u64::from(pool) * u64::from(shape.record_words()),
        sizes[0].1,
        sizes[1].1,
        sizes[2].1,
        sizes[3].1,
        u64::from(Tables::set_words(shape, stage)) * sets,
        sizes[4].1,
        slots * u64::from(chunks(shape)) * u64::from(shape.hidden),
    ];
    (b, words)
}

#[test]
fn index_replay_fits_the_buffers_in_the_real_shape() {
    let pool = 160u32;
    let sets = 4u64;
    for stage in [1u32, 2, 4, 8] {
        let (b, mut words) = host_buffers(REAL, stage, pool, sets);
        let lim = Limits2 {
            hidden: words[3] as u32,
            mask: words[5] as u32,
            part: words[4] as u32,
            y: words[7] as u32,
            uppart: words[8] as u32,
        };
        let sel: Vec<u32> = (0..stage * REAL.top_k).map(|i| pool - 1 - i).collect();
        let w = vec![0.1f32; sel.len()];
        let t = Tables::build(REAL, stage, pool, &sel, &w, stage).unwrap();
        let set_words = Tables::set_words(REAL, stage);
        for (name, v) in V2::catalogue() {
            if v.check(REAL, stage).is_err() {
                continue;
            }
            let mut reach = [0u64; 9];
            for s in 0..sets as u32 {
                for st in v.steps(lim, REAL, &b, &t, s * set_words) {
                    let Step::Dispatch(d) = st else { continue };
                    let spans = v.spans(REAL, &d, &t, CTL_WORDS);
                    let ok = check_spans_with(&|id| Ok(words[id.0 as usize]), &d, &spans, name);
                    assert!(ok.is_ok(), "{name} r{stage}: {ok:?}");
                    for sp in spans {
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
                    v.steps(lim, REAL, &b, &t, s * set_words).iter().any(|st| {
                        let Step::Dispatch(d) = st else { return false };
                        let spans = v.spans(REAL, d, &t, CTL_WORDS);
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
fn every_kernel_is_generated_in_the_real_shape() {
    for (name, v) in V2::catalogue() {
        for stage in [1, 2, 4, 8] {
            for skip in [false, true] {
                for mode in Mode::ALL {
                    let r = v2e::kernels(v, REAL, stage, skip, mode);
                    let std_up = v.up == v2e::Up2::Std;
                    assert_eq!(
                        r.is_ok(),
                        mode == Mode::Full || !std_up,
                        "{name} r{stage} {mode:?}: {r:?}"
                    );
                }
            }
        }
    }
    for p in probe::catalogue() {
        probe::pattern_glsl(p).unwrap();
    }
}

#[test]
fn second_round_variants_match_their_twins_on_the_device() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant2 experts") else {
        return;
    };
    let mut ledger = Ledger::search();
    let mut pipes = Pipelines::default();
    let mut shapes = vec![
        ExpertShape {
            latent: 128,
            hidden: 256,
            top_k: 4,
        },
        ExpertShape {
            latent: 96,
            hidden: 192,
            top_k: 3,
        },
        ExpertShape {
            latent: 256,
            hidden: 128,
            top_k: 3,
        },
    ];
    if let Some(s) = tiny_shape() {
        shapes.push(s);
    }
    let mut checked = 0;
    for shape in shapes {
        for zero in [None, Some(0.8)] {
            let distinct = random_experts(shape, 5, 0x52, zero);
            let pool_n = 12;
            let mut pools: Vec<Pool2> = Vec::new();
            for stage in [1u32, 2, 4, 8] {
                for same in [true, false] {
                    let rig = Rig2::new(
                        &mut gpu,
                        &mut ledger,
                        shape,
                        pool_n,
                        stage,
                        2,
                        0x99 + u64::from(stage),
                        same,
                        zero.is_some(),
                    )
                    .unwrap();
                    let mut contenders: Vec<(String, Contender, bool)> = V2::catalogue()
                        .into_iter()
                        .map(|(n, v)| (n.to_string(), Contender::New(v), true))
                        .collect();
                    contenders.push(("old-std".into(), Contender::Old(ExpertVariant::STD), false));
                    for (name, c, new) in contenders {
                        if let Contender::New(v) = c
                            && v.check(shape, stage).is_err()
                        {
                            continue;
                        }
                        let lay = c.layout();
                        if !pools.iter().any(|p| p.layout == lay) {
                            pools.push(
                                Pool2::new(&mut gpu, &mut ledger, &distinct, pool_n, lay).unwrap(),
                            );
                        }
                        let pool = pools.iter().find(|p| p.layout == lay).unwrap().buffer;
                        let skip = zero.is_some();
                        let srcs = match c {
                            Contender::New(v) => {
                                v2e::kernels(v, shape, stage, skip, Mode::Full).unwrap()
                            }
                            Contender::Old(v) => {
                                moe_vk::variant::expert::kernels(v, shape, stage, skip, Mode::Full)
                                    .unwrap()
                            }
                        };
                        let p = pipelines(&mut gpu, &mut kernels, &mut pipes, &srcs).unwrap();
                        let (want, _) = rig.twin(&distinct, c.order(shape));
                        let r = rig.check(&mut gpu, &p, c, pool, &want).unwrap();
                        assert!(
                            r.ok(),
                            "{name} {} r{stage} zero {zero:?} same {same}: {} of {} bits equal",
                            shape.name(),
                            r.bit_equal,
                            r.values
                        );
                        checked += 1;
                        if new && let Contender::New(v) = c {
                            for mode in [Mode::LaunchOnly, Mode::LoadOnly, Mode::ComputeOnly] {
                                if let Ok(srcs) = v2e::kernels(v, shape, stage, skip, mode) {
                                    let p = pipelines(&mut gpu, &mut kernels, &mut pipes, &srcs)
                                        .unwrap();
                                    let (steps, _) = rig.steps(&gpu, c, pool, 1, None).unwrap();
                                    submit(&mut gpu, &p, 1, &mut |_| steps.clone()).unwrap();
                                }
                            }
                        }
                    }
                    rig.free(&mut gpu, &mut ledger);
                }
            }
            for p in pools {
                p.free(&mut gpu, &mut ledger);
            }
        }
    }
    assert!(checked > 100, "only {checked} checks ran");
    assert_eq!(ledger.held, 0);
}

#[test]
fn load_pattern_probes_run_on_the_device() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant2 probes") else {
        return;
    };
    let mut ledger = Ledger::search();
    let mut pipes = Pipelines::default();
    let buf = ledger.create(&mut gpu, 4 << 20, false).unwrap();
    let out = ledger.create(&mut gpu, 1 << 16, false).unwrap();
    for p in probe::catalogue() {
        let k = probe::pattern_glsl(p).unwrap();
        let pl = pipelines(&mut gpu, &mut kernels, &mut pipes, &[k]).unwrap();
        for groups in [1u32, 4, 16] {
            let (steps, total) =
                probe::pattern_steps(&gpu, p, buf, out, 0, 1 << 20, groups).unwrap();
            assert!(total > 0 && total <= 1 << 20);
            submit(&mut gpu, &pl, 1, &mut |_| steps.clone()).unwrap();
        }
        // A range past the end of the buffer is refused before anything runs.
        assert!(probe::pattern_steps(&gpu, p, buf, out, (1 << 20) - 4096, 1 << 20, 1).is_err());
    }
    ledger.destroy(&mut gpu, buf);
    ledger.destroy(&mut gpu, out);
}
