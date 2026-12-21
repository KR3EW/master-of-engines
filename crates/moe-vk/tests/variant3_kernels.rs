//! Kernel variants of the third search round: index replay against the
//! buffers in the real shapes (host only), and every variant against its
//! twin on a real device (skipped without one). Every variant must return
//! the twin's bits.

mod common;

use moe_vk::BufferId;
use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::variant::rig::{Ledger, Mode, Pipelines, Step, check_spans_with};
use moe_vk::variant3::dense::{self as v3d, DenseV3, FUSED_STREAMS, Form};
use moe_vk::variant3::gdp::{self as v3g, ReadV, StateV};
use moe_vk::variant3::search::{
    CTL_WORDS, ChainKinds, ChainRig, Check3, D, DenseRig3, EPS, MAX_STAGE, ReadRig, STREAMS,
    StateRig, WO_PLAN,
};
use moe_vk::{Gpu, Kernels};

/// Runs `f` again when a submission ran past the abort limit: on a shared,
/// loaded machine another process can hold the device for a moment. The
/// limit stays; at most three attempts.
fn again<T>(mut f: impl FnMut() -> moe_vk::Result<T>) -> T {
    for attempt in 1..=3 {
        match f() {
            Ok(v) => return v,
            Err(moe_vk::Error::SafetyStop { seconds, .. }) if attempt < 3 => {
                eprintln!("submission took {seconds:.3} s (device busy), attempt {attempt}; again");
            }
            Err(e) => panic!("{e}"),
        }
    }
    unreachable!()
}

/// [`again`] for a check: also runs it again when not a single output was
/// written (all values still the poison the check wrote first), which on a
/// shared, loaded machine happened to submissions of other variants at
/// random; a variant that computes wrong values fails at once.
fn check_again(mut f: impl FnMut() -> moe_vk::Result<Check3>) -> Check3 {
    for attempt in 1..=3 {
        let c = again(&mut f);
        let unwritten =
            c.bit_equal == 0 && c.equal_up_to_zero_sign == 0 && c.worst_rel.is_infinite();
        if c.ok || !unwritten || attempt == 3 {
            return c;
        }
        eprintln!("no output written (attempt {attempt}); again");
    }
    unreachable!()
}

fn form(format: WeightFormat, rows: u32, cols: u32, plan: RowPlan) -> Form {
    Form {
        format,
        rows,
        cols,
        plan,
    }
}

/// The dense forms of `fast-v0` and `dense8-v0`.
fn real_forms() -> Vec<Form> {
    let w = RowPlan::WIDE;
    let i = WeightFormat::int_e4m4;
    let f8 = WeightFormat::FP8;
    vec![
        form(i(4), 18528, 3072, w),
        form(i(6), 3072, 1536, WO_PLAN),
        form(i(6), 4608, 3072, w),
        form(i(6), 3072, 4096, w),
        form(i(8), 512, 3072, w),
        form(i(5), 768, 3072, w),
        form(i(5), 3072, 768, w),
        form(i(5), 4096, 3072, w),
        form(i(5), 3072, 4096, w),
        form(i(5), 12288, 3072, w),
        form(i(5), 3072, 12288, w),
        form(i(8), 18528, 3072, w),
        form(i(8), 3072, 1536, WO_PLAN),
        form(i(8), 1280, 3072, w),
        form(i(8), 3072, 768, w),
        form(f8, 4608, 3072, w),
        form(f8, 3072, 4096, w),
        form(f8, 12288, 3072, w),
        form(f8, 3072, 12288, w),
    ]
}

/// Replays every dispatch of every variant in the real shapes against the
/// buffer sizes the rig allocates; then shrinks each buffer to one word
/// below the furthest word the replay reaches and expects it to notice.
#[test]
fn dense_index_replay_fits_in_the_real_shapes() {
    let mut checked = 0;
    for f in real_forms() {
        for stage in [1u32, 2, 4, 8] {
            for (name, v) in DenseV3::catalogue() {
                if v3d::kernel(v, &f, stage, Mode::Full).is_err() {
                    continue;
                }
                let x_words = if v.rowvec() {
                    u64::from(f.cols * 4 * v3d::rowvec_width(MAX_STAGE))
                } else {
                    u64::from(MAX_STAGE * f.cols)
                };
                let sp_words =
                    u64::from(MAX_STAGE * FUSED_STREAMS * f.cols + FUSED_STREAMS + f.cols);
                let mut words = [
                    CTL_WORDS,
                    f.matrix_words(v),
                    x_words,
                    u64::from(MAX_STAGE * f.rows),
                    sp_words,
                ];
                let mut d = v3d::dispatch(
                    v,
                    &f,
                    stage,
                    f.rows,
                    stage,
                    [
                        BufferId(0),
                        BufferId(1),
                        BufferId(2),
                        BufferId(3),
                        BufferId(4),
                    ],
                    0,
                    words[3] as u32,
                )
                .unwrap();
                d.pc[7] = f.rows;
                if v.fused_read() {
                    let stride = FUSED_STREAMS * f.cols;
                    v3d::set_streams(&mut d, 0, stride, MAX_STAGE * stride);
                }
                let spans = v3d::spans(v, &f, stage, stage, &d, CTL_WORDS);
                let ok = check_spans_with(&|id| Ok(words[id.0 as usize]), &d, &spans, name);
                assert!(ok.is_ok(), "{name} {} r{stage}: {ok:?}", f.name());
                let mut reach = [0u64; 5];
                for sp in &spans {
                    let id = d.buffers[sp.binding].0 as usize;
                    reach[id] = reach[id].max(sp.end);
                }
                for id in 1..5 {
                    if reach[id] == 0 {
                        continue;
                    }
                    let saved = words[id];
                    words[id] = reach[id] - 1;
                    let bad = check_spans_with(&|x| Ok(words[x.0 as usize]), &d, &spans, name);
                    words[id] = saved;
                    assert!(bad.is_err(), "{name} {} r{stage}: buffer {id}", f.name());
                }
                // The weight range covers the whole matrix in its layout.
                assert_eq!(
                    reach[1],
                    (u64::from(f.rows) - 1) * u64::from(f.row_stride(v)) + u64::from(f.row_words())
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 600, "{checked} dispatches replayed");
}

/// Every kernel of the lead forms and of the GDP family translates.
#[test]
fn kernels_translate_when_a_compiler_is_present() {
    let mut compiler = moe_vk::compile::Compiler::new(None);
    if !compiler.glslc_available() {
        eprintln!("SKIP kernels_translate_when_a_compiler_is_present: no `glslc`");
        return;
    }
    let forms = [
        form(WeightFormat::int_e4m4(4), 18528, 3072, RowPlan::WIDE),
        form(WeightFormat::int_e4m4(6), 3072, 1536, WO_PLAN),
        form(WeightFormat::int_e4m4(5), 3072, 768, RowPlan::WIDE),
        form(WeightFormat::FP8, 4096, 3072, RowPlan::WIDE),
    ];
    for f in &forms {
        for (_, v) in DenseV3::catalogue() {
            for stage in [1, 8] {
                for mode in Mode::ALL {
                    if let Ok(k) = v3d::kernel(v, f, stage, mode) {
                        compiler
                            .spirv(&k.glsl)
                            .unwrap_or_else(|e| panic!("{}: {e}", k.id));
                    }
                }
            }
        }
    }
    let shape = moe_twin::trunk::GdpShape::NANO;
    for (_, v) in ReadV::catalogue() {
        let k = v3g::read_kernel(v, D, STREAMS, EPS).unwrap();
        compiler
            .spirv(&k.glsl)
            .unwrap_or_else(|e| panic!("{}: {e}", k.id));
    }
    for (_, v) in StateV::catalogue() {
        for stage in [1, 8] {
            let k = v3g::state_kernel(v, &shape, EPS, stage).unwrap();
            compiler
                .spirv(&k.glsl)
                .unwrap_or_else(|e| panic!("{}: {e}", k.id));
        }
    }
}

fn run_dense(gpu: &mut Gpu, kernels: &mut Kernels, pipes: &mut Pipelines, f: Form) -> usize {
    let mut ledger = Ledger::search();
    let limit = gpu.caps().max_shared_memory_size;
    let mut rig = DenseRig3::new(gpu, &mut ledger, f, 2, 0xD5 ^ u64::from(f.cols), true).unwrap();
    let mut checked = 0;
    for stage in [1u32, 2, 4, 8] {
        let plain = rig.twin(stage, false);
        let fused = if rig.has_streams() && stage <= 4 {
            rig.twin(stage, true)
        } else {
            Vec::new()
        };
        for (name, v) in DenseV3::catalogue() {
            let Ok(src) = v3d::kernel(v, &f, stage, Mode::Full) else {
                continue;
            };
            if v3d::shared_bytes(v, &f, stage) > limit || (v.fused_read() && fused.is_empty()) {
                continue;
            }
            rig.prepare(gpu, &mut ledger, v).unwrap();
            let p = pipes.get(gpu, kernels, &src).unwrap();
            let want = if v.fused_read() { &fused } else { &plain };
            let c = check_again(|| rig.check(gpu, &[p], v, stage, want));
            assert!(
                c.ok,
                "{name} {} r{stage}: {} of {} bits equal (worst {:e})",
                f.name(),
                c.bit_equal,
                c.values,
                c.worst_rel
            );
            // The counter-probes run without a fault.
            if v.has_probes() {
                for mode in [Mode::LaunchOnly, Mode::LoadOnly, Mode::ComputeOnly] {
                    let k = v3d::kernel(v, &f, stage, mode).unwrap();
                    let pp = pipes.get(gpu, kernels, &k).unwrap();
                    let (steps, _) = rig.steps(gpu, v, stage, 1, None).unwrap();
                    again(|| moe_vk::variant::rig::submit(gpu, &[pp], 1, &mut |_| steps.clone()));
                }
            }
            checked += 1;
        }
    }
    rig.prepare(gpu, &mut ledger, DenseV3::Std).unwrap();
    rig.free(gpu, &mut ledger);
    checked
}

/// Every dense variant returns the twin's bits: all formats, both lane
/// counts, compact slots (fewer blocks than lanes), the fused read, the
/// padded layout, 1-8 rows.
#[test]
fn dense_variants_match_the_twin_on_the_device() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant3 dense") else {
        return;
    };
    let mut pipes = Pipelines::default();
    let i = WeightFormat::int_e4m4;
    let mut checked = 0;
    for f in [
        form(i(4), 96, 3072, RowPlan::WIDE),
        form(i(5), 70, 768, RowPlan::WIDE),
        form(i(6), 66, 1536, WO_PLAN),
        form(i(6), 40, 384, WO_PLAN),
        form(i(8), 33, 2048, RowPlan::WIDE),
        form(i(5), 24, 4096, RowPlan::WIDE),
        form(WeightFormat::FP8, 50, 1024, RowPlan::WIDE),
        form(i(4), 17, 64, RowPlan::WIDE),
    ] {
        checked += run_dense(&mut gpu, &mut kernels, &mut pipes, f);
    }
    assert!(checked > 300, "{checked} checks");
}

/// The read and state variants return the twin's bits (outputs and the
/// state the last row wrote), and the chains of the search the bits of the
/// chained twins.
#[test]
fn gdp_variants_match_the_twin_on_the_device() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant3 gdp") else {
        return;
    };
    let mut pipes = Pipelines::default();
    let mut ledger = Ledger::search();
    let shape = moe_twin::trunk::GdpShape::NANO;
    for stage in [1u32, 2, 4, 8] {
        let rig = ReadRig::new(&mut gpu, &mut ledger, stage, 9 + u64::from(stage)).unwrap();
        let want = rig.twin();
        for (name, v) in ReadV::catalogue() {
            let k = v3g::read_kernel(v, D, STREAMS, EPS).unwrap();
            let p = pipes.get(&mut gpu, &mut kernels, &k).unwrap();
            let c = check_again(|| rig.check(&mut gpu, &[p], &want));
            assert!(
                c.ok,
                "read {name} r{stage}: {} of {}",
                c.bit_equal, c.values
            );
        }
        rig.free(&mut gpu, &mut ledger);
        let limit = gpu.caps().max_shared_memory_size;
        // The model's shape, and a small one in which the state fits the
        // shared memory of small devices too.
        let small = moe_twin::trunk::GdpShape {
            heads: 3,
            key_dim: 64,
            value_dim: 32,
            steps: 3,
            taps: 4,
        };
        for sh in [shape, small] {
            let rig =
                StateRig::with_shape(&mut gpu, &mut ledger, sh, stage, 2, 0x31 + u64::from(stage))
                    .unwrap();
            let want = rig.twin_of(&rig.proj);
            for (name, v) in StateV::catalogue() {
                if v3g::state_shared_bytes(v, &sh) > limit {
                    eprintln!("state {name} r{stage}: shared memory above the device's limit");
                    continue;
                }
                let k = v3g::state_kernel(v, &sh, EPS, stage).unwrap();
                let p = pipes.get(&mut gpu, &mut kernels, &k).unwrap();
                let (c, cz) = again(|| rig.check(&mut gpu, &[p], &want));
                assert!(
                    c.ok,
                    "state {name} r{stage}: {} of {}",
                    c.bit_equal, c.values
                );
                assert!(
                    cz.ok,
                    "state {name} r{stage} state: {} of {}",
                    cz.bit_equal, cz.values
                );
                // The second set of slots gives the same outputs.
                let (st, _) = rig.steps(&gpu, 1).unwrap();
                again(|| moe_vk::variant::rig::submit(&mut gpu, &[p], 1, &mut |_| st.clone()));
            }
            rig.free(&mut gpu, &mut ledger);
        }
    }
    let std = ChainKinds {
        read: ReadV::Std,
        proj: DenseV3::Std,
        state: StateV::Std,
        wo: DenseV3::Std,
    };
    let fused = DenseV3::catalogue()
        .into_iter()
        .find(|(n, _)| *n == "fused-read")
        .unwrap()
        .1;
    let tile = DenseV3::catalogue()
        .into_iter()
        .find(|(n, _)| *n == "tile4-word")
        .unwrap()
        .1;
    let limit = gpu.caps().max_shared_memory_size;
    for stage in [1u32, 2] {
        let mut rig = ChainRig::new(
            &mut gpu,
            &mut ledger,
            stage,
            2,
            2,
            2,
            0xC0 + u64::from(stage),
        )
        .unwrap();
        let want = rig.twin();
        let kinds = [
            std,
            ChainKinds {
                read: ReadV::Pre { shuffle: true },
                state: StateV::Gen {
                    lds: false,
                    shuffle: true,
                },
                ..std
            },
            ChainKinds {
                read: ReadV::Pre { shuffle: false },
                proj: fused,
                state: StateV::Gen {
                    lds: true,
                    shuffle: false,
                },
                wo: tile,
            },
        ];
        for k in kinds {
            let pf = Form {
                format: WeightFormat::int_e4m4(4),
                rows: shape.proj_rows(),
                cols: D,
                plan: RowPlan::WIDE,
            };
            if v3d::shared_bytes(k.proj, &pf, stage) > limit
                || v3g::state_shared_bytes(k.state, &shape) > limit
            {
                continue;
            }
            rig.proj.prepare(&mut gpu, &mut ledger, k.proj).unwrap();
            let srcs = [
                v3g::read_kernel(k.read, D, STREAMS, EPS).unwrap(),
                v3d::kernel(k.proj, &pf, stage, Mode::Full).unwrap(),
                v3g::state_kernel(k.state, &shape, EPS, stage).unwrap(),
                v3d::kernel(
                    k.wo,
                    &Form {
                        format: WeightFormat::int_e4m4(6),
                        rows: D,
                        cols: shape.gate_len(),
                        plan: WO_PLAN,
                    },
                    stage,
                    Mode::Full,
                )
                .unwrap(),
            ];
            let p: Vec<_> = srcs
                .iter()
                .map(|s| pipes.get(&mut gpu, &mut kernels, s).unwrap())
                .collect();
            let c = check_again(|| rig.check(&mut gpu, &p, k, &want));
            assert!(
                c.ok,
                "chain {k:?} r{stage}: {} of {}",
                c.bit_equal, c.values
            );
            let (steps, _) = rig.steps(&gpu, k, 1).unwrap();
            assert!(steps.iter().any(|s| matches!(s, Step::Barrier)));
        }
        rig.free(&mut gpu, &mut ledger);
    }
}
