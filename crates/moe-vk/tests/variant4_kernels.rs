//! Kernel variants of the fourth search round: every variant of the small
//! kernels returns the bits of its standard kernel on a real device, the new
//! tilings of the dense product the bits of their twin, with 64- and (where
//! the device offers it) 32-lane waves. Skipped without a device.

mod common;

use moe_vk::kernelgen::{RowPlan, WeightFormat};
use moe_vk::variant::rig::{Ledger, Mode, Pipelines};
use moe_vk::variant3::dense::{self as v3d, DenseV3, Form};
use moe_vk::variant3::search::{DenseRig3, WO_PLAN};
use moe_vk::variant4::big::WavePipelines;
use moe_vk::variant4::small::{self as v4s, Small, SmallRig, SmallShape};

/// Runs `f` again when a submission ran past the abort limit (another
/// process on a shared machine); at most three attempts, limit unchanged.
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

#[test]
fn small_variants_give_the_bits_of_the_standard() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant4 small") else {
        return;
    };
    let mut pipes = Pipelines::default();
    let mut ledger = Ledger::search();
    let small = SmallShape {
        d: 256,
        streams: 3,
        latent: 128,
        experts: 128,
        top_k: 6,
        eps: 1e-5,
    };
    let mut checked = 0;
    for shape in [SmallShape::NANO, small] {
        for kind in [Small::ReadPair, Small::MixNorm, Small::Router] {
            for rows in [1u32, 2, 3, 4, 8] {
                let rig = SmallRig::new(
                    &mut gpu,
                    &mut ledger,
                    kind,
                    &shape,
                    rows,
                    77 + u64::from(rows),
                )
                .unwrap();
                let std_k = v4s::kernel(kind, false, &shape).unwrap();
                let sp = pipes.get(&mut gpu, &mut kernels, &std_k).unwrap();
                for (name, generated) in kind.variants() {
                    let k = v4s::kernel(kind, generated, &shape).unwrap();
                    let p = pipes.get(&mut gpu, &mut kernels, &k).unwrap();
                    let c = again(|| rig.check(&mut gpu, &[sp], &[p]));
                    assert!(
                        c.ok,
                        "{} {name} d{} r{rows}: {} of {} words equal",
                        kind.name(),
                        shape.d,
                        c.bit_equal,
                        c.values
                    );
                    checked += 1;
                }
                rig.free(&mut gpu, &mut ledger);
            }
        }
    }
    // The measurement-only rigs run.
    for kind in [Small::Embed, Small::Empty] {
        let rig = SmallRig::new(&mut gpu, &mut ledger, kind, &SmallShape::NANO, 2, 5).unwrap();
        let k = v4s::kernel(kind, false, &SmallShape::NANO).unwrap();
        let p = pipes.get(&mut gpu, &mut kernels, &k).unwrap();
        again(|| rig.output(&mut gpu, &[p]));
        rig.free(&mut gpu, &mut ledger);
    }
    assert!(checked >= 60, "{checked} checks");
}

#[test]
fn new_tilings_and_waves_give_the_bits_of_the_twin() {
    let Some((mut gpu, mut kernels)) = common::gpu("variant4 dense") else {
        return;
    };
    let mut ledger = Ledger::search();
    let mut wp = WavePipelines::default();
    let mut waves = vec![None];
    if let Some((lo, hi)) = gpu.subgroup_size_range()
        && (lo..=hi).contains(&32)
    {
        waves.push(Some(32));
    }
    eprintln!("waves {waves:?}, range {:?}", gpu.subgroup_size_range());
    let limit = gpu.caps().max_shared_memory_size;
    let i = WeightFormat::int_e4m4;
    let mut checked = 0;
    for f in [
        Form {
            format: i(4),
            rows: 70,
            cols: 3072,
            plan: RowPlan::WIDE,
        },
        Form {
            format: i(6),
            rows: 40,
            cols: 1536,
            plan: WO_PLAN,
        },
        Form {
            format: i(5),
            rows: 33,
            cols: 768,
            plan: RowPlan::WIDE,
        },
    ] {
        let mut rig =
            DenseRig3::new(&mut gpu, &mut ledger, f, 2, 0xB0 ^ u64::from(f.cols), false).unwrap();
        for stage in [1u32, 2, 4, 8] {
            let want = rig.twin(stage, false);
            for name in [
                "std",
                "tile4-bfe",
                "rowvec-bfe",
                "rowvec-g4-bfe",
                "tile4-word",
            ] {
                let v = DenseV3::catalogue()
                    .into_iter()
                    .find(|(n, _)| *n == name)
                    .unwrap()
                    .1;
                let Ok(k) = v3d::kernel(v, &f, stage, Mode::Full) else {
                    continue;
                };
                if v3d::shared_bytes(v, &f, stage) > limit {
                    continue;
                }
                rig.prepare(&mut gpu, &mut ledger, v).unwrap();
                for &w in &waves {
                    let p = wp.get(&mut gpu, &mut kernels, &k, w).unwrap();
                    let c = again(|| rig.check(&mut gpu, &[p], v, stage, &want));
                    assert!(
                        c.ok,
                        "{name} {w:?} {} r{stage}: {} of {}",
                        f.name(),
                        c.bit_equal,
                        c.values
                    );
                    checked += 1;
                }
            }
        }
        rig.free(&mut gpu, &mut ledger);
    }
    assert!(checked > 40, "{checked} checks");
}

#[test]
fn every_kernel_of_the_round_generates() {
    for kind in Small::ALL {
        for (_, generated) in kind.variants() {
            assert!(v4s::kernel(kind, generated, &SmallShape::NANO).is_ok());
        }
    }
    let f = Form {
        format: WeightFormat::int_e4m4(4),
        rows: 18528,
        cols: 3072,
        plan: RowPlan::WIDE,
    };
    for name in ["tile4-bfe", "rowvec-bfe", "rowvec-g4-bfe"] {
        let v = DenseV3::catalogue()
            .into_iter()
            .find(|(n, _)| *n == name)
            .unwrap()
            .1;
        for r in [1, 2, 4, 8] {
            assert!(v3d::kernel(v, &f, r, Mode::Full).is_ok(), "{name} r{r}");
        }
    }
}
